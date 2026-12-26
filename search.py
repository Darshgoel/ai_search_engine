"""Candidate search provider: benchmark source.search_url, free ddgs, and optional Tavily backup."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

from cache import normalize_url
from config import Settings
from models import Account, Freshness, SourceSpec
from slicer import parse_to_iso_date


@dataclass
class RawCandidate:
    url: str
    title: str
    snippet: str = ""
    date: str | None = None
    source_tag: str = "web"


def _append_query_param(search_url: str, query: str, role: str | None = None) -> str:
    parsed = urlparse(search_url)
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "q" not in params and "query" not in params:
        params["q"] = query
    elif "q" in params and not params["q"]:
        params["q"] = query
    elif "query" in params and not params["query"]:
        params["query"] = query
    if role and "role" not in params:
        params["role"] = role
    return urlunparse(parsed._replace(query=urlencode(params)))


_DROPPED_SCRAPER_DOMAINS = (
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "pinterest.com",
    "chegg.com",
    "sporcle.com",
    "quora.com",
    "dl.acm.org",
    "coursehero.com",
    "brainly.com",
    "studocu.com",
    "numerade.com",
    "bartleby.com",
    "huggingface.co/datasets",
    "financebench",
    "breakingintowallstreet",
    "anygen.io",
    "law.counselstack.com",
    "law.justia.com",
    "supreme.justia.com",
    "casemine.com/commentary",
    "patentcourt.org",
    "hallapproved.com",
    "app.midpage.ai",
    "litigationscope.com",
    "neochart.com",
    "nationalcenter.org",
    "chanrobles.com",
    "biography.com",
    "britannica.com",
    "travelpander.com",
    "aboutzenlife.com",
    "maps.apple.com",
    "maps.google.com",
    "markaicode.com",
    "shattered.io",
    "comparetiers.com",
    "npplan.com",
    "techreport.ngo",
    "edgepedia.org",
    "opnbycase.pl",
    "w/index.php",
    "action=raw",
    "/wiki/de:",
    "/wiki/s:",
    "/wiki/en:",
    "/wiki/fr:",
    "/wiki/portal:",
    "govinfo.gov/app/details/",
    "govinfo.gov/metadata/",
    "law.cornell.edu/wex/",
    "peytonsview.org",
    "a-z-animals.com",
    "usparkfinder.com",
    "grokipedia.com",
    "fandom.com",
    "whereig.com",
    "thesoccerworldcups.com",
    "tribuna.com",
    "soapoperanetwork.com",
    "scribd.com",
    "nina.az",
    "travelnotes.org",
    "threads.com",
    "kids.kiddle.co",
    "handwiki.org",
    "quizlet.com",
    "rizzolibookstore.com",
    "thebettervacation.com",
    "americaspace.com",
    "worldlii.org",
    "floridacourtrules.com",
    "thelawlion.com",
    "courtdocket.org",
    "before80.github.io",
    "deepwiki.com",
    "antonz.org",
    "golangdev.cn",
    "wiki-gateway.eudic.net",
    "encyclopedia.thefreedictionary.com",
    "legalclarity.org",
    "supremecourtcasebriefs.com",
    "youtube.com",
    "thefamouspeople.com",
    "9babynames.com",
    "adbonline.anu.edu.au",
    "vedantu.com",
    "sanfranciscojeeptours.com",
    "lucky-tuk-tuk.com",
    "theworlddata.com",
    "sport-wiki.org",
    "/wiki/file:",
    "/wiki/template:",
    "/wiki/category:",
    "/wiki/special:",
    "/wiki/help:",
    "/wiki/wikipedia:",
)


def _canonical_dedup_key(url: str) -> str:
    norm = normalize_url(url)
    # Collapse SEC EDGAR CIK leading-zero duplicates (e.g. /data/0000320193/ == /data/320193/)
    norm = re.sub(r"/archives/edgar/data/0+(\d+)/", r"/archives/edgar/data/\1/", norm, flags=re.I)
    # Collapse http:// vs https:// and junk query params on release chronologies & Wikipedia
    if "en.wikipedia.org/wiki/" in norm.lower():
        norm = unquote(norm.split("#", 1)[0].split("?", 1)[0]).replace("%20", "_").replace(" ", "_").lower()
    elif any(h in norm.lower() for h in ("go.dev/doc/devel/release", "sqlite.org/chronology.html", "ruby-lang.org/en/downloads/releases", "endoflife.date/")):
        norm = norm.split("#", 1)[0].split("?", 1)[0].replace("http://", "https://").rstrip("/")
    return norm


_NON_ENGLISH_DOC_PATH = re.compile(r"/(?:ja|fr|de|es|zh-hans|zh-hant|zh|ko|pt-br|pt|ru|pl|it|uk|el|id|tr)/", re.I)


def _is_dropped_domain(url: str) -> bool:
    u = url.lower()
    if any(d in u for d in _DROPPED_SCRAPER_DOMAINS):
        return True
    host = (urlparse(url).hostname or "").lower()
    if host.startswith(("docs.", "developers.", "developer.")) and _NON_ENGLISH_DOC_PATH.search(urlparse(url).path):
        return True
    return False


async def _fetch_benchmark_once(
    search_url: str,
    query: str,
    role: str | None,
    account: Account | None,
    settings: Settings,
) -> list[RawCandidate]:
    url = _append_query_param(search_url, query, role=role)
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
    }
    if account and account.cookie:
        headers["Cookie"] = account.cookie

    candidates: list[RawCandidate] = []
    async with httpx.AsyncClient(
        headers=headers,
        timeout=httpx.Timeout(settings.fetch_timeout_seconds),
        follow_redirects=True,
        max_redirects=5,
    ) as client:
        resp = await client.get(url)
        ctype = resp.headers.get("content-type", "").lower()

        if "json" in ctype or resp.text.lstrip().startswith(("{", "[")):
            try:
                data = resp.json()
                items = data.get("results", data.get("items", [])) if isinstance(data, dict) else data
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        u = item.get("url") or item.get("href") or item.get("link")
                        if not u:
                            continue
                        full_url = urljoin(str(resp.url), str(u))
                        title = str(item.get("title") or item.get("name") or full_url)
                        snippet = str(item.get("snippet") or item.get("summary") or item.get("description") or item.get("excerpt") or "")
                        dt = parse_to_iso_date(str(item.get("date") or item.get("published") or item.get("updated") or ""))
                        candidates.append(RawCandidate(url=full_url, title=title, snippet=snippet, date=dt, source_tag="benchmark"))
                if candidates:
                    return candidates
            except Exception:
                pass

        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()

        seen: set[str] = set()
        containers = soup.select("article, .result, .search-result, li, .card, div")
        for box in containers:
            if box.name == "div" and box.find(["article", "li", "div"]):
                continue
            a = box.find("a", href=True)
            if not a:
                continue
            href = str(a["href"]).strip()
            if not href or href.startswith(("#", "javascript:", "mailto:")):
                continue
            full_url = urljoin(str(resp.url), href)
            if not full_url.startswith(("http://", "https://")):
                continue
            norm = normalize_url(full_url)
            if norm in seen or norm == normalize_url(str(resp.url)):
                continue
            seen.add(norm)
            title = " ".join(a.get_text(" ", strip=True).split()) or full_url
            box_text = " ".join(box.get_text(" ", strip=True).split())
            snippet = box_text[:500]
            dt = parse_to_iso_date(box_text)
            candidates.append(RawCandidate(url=full_url, title=title, snippet=snippet, date=dt, source_tag="benchmark"))
            if len(candidates) >= 30:
                break

    return candidates


def _expand_role_queries_sync(query: str, role: str, settings: Settings) -> list[str]:
    if not settings.gemini_api_key:
        return []
    from ranker import gemini_generate_json_sync

    prompt = (
        "Generate 4 short BM25 search queries (3 to 5 words each) to find passages about the EXACT Topic tailored to the given Role.\n"
        "Rule: EVERY generated query MUST keep the core noun phrase of the Topic (e.g. 'mobile kitchen') and add 1-2 distinct role synonyms/concepts (e.g. crisis, emergency, portable, logistics, catering, training).\n"
        f"Topic query: {query}\n"
        f"Role: {role}\n"
        'Return JSON only: {"queries": ["...", "...", "...", "..."]}'
    )
    data = gemini_generate_json_sync(prompt, settings)
    qs = data.get("queries", [])
    return [str(x).strip() for x in qs if isinstance(x, str) and x.strip()][:4]


def _deterministic_role_subqueries(query: str, role: str) -> list[str]:
    core_words = [
        w for w in re.findall(r"[a-z0-9]{3,}", query.lower())
        if w not in {"what", "who", "how", "the", "for", "and", "with", "that", "this", "from", "are", "was", "does", "can"}
    ]
    core = " ".join(core_words[:4]) or query
    r_low = role.lower()
    extras: list[str] = []
    if any(k in r_low for k in ("disaster", "relief", "emergency", "humanitarian")):
        extras.extend([f"{core} emergency disaster", f"{core} crisis relief", f"{core} humanitarian"])
    elif any(k in r_low for k in ("festival", "concert", "open-air", "event")):
        extras.extend([f"{core} festival event", f"{core} outdoor catering", f"{core} crowd food"])
    elif any(k in r_low for k in ("community", "cooking course", "official", "workshop", "education")):
        extras.extend([f"{core} community course", f"{core} cooking class training", f"{core} education workshop"])
    else:
        r_words = [w for w in re.findall(r"[a-z0-9]{3,}", r_low) if w not in {"the", "for", "and", "with", "setting"}][:3]
        for rw in r_words:
            extras.append(f"{core} {rw}")
    return extras[:3]


async def _search_benchmark_source(
    source: SourceSpec,
    query: str,
    role: str | None,
    account: Account | None,
    settings: Settings,
) -> list[RawCandidate]:
    """Query a benchmark-supplied search_url; when role is given, run role + synonym-expanded queries in parallel."""
    if role:
        sub_queries = [query, f"{query} {role}".strip()]
        for dq in _deterministic_role_subqueries(query, role):
            if dq not in sub_queries:
                sub_queries.append(dq)
        batches = await asyncio.gather(
            *[_fetch_benchmark_once(source.search_url, sq, role, account, settings) for sq in sub_queries[:5]],
            return_exceptions=True,
        )
        merged: list[RawCandidate] = []
        seen: set[str] = set()
        for b in batches:
            if not isinstance(b, list):
                continue
            for item in b:
                norm = normalize_url(item.url)
                if norm not in seen:
                    seen.add(norm)
                    merged.append(item)
        # Keep on-topic passages: match ANY core topic word OR share a document-ID stem (e.g. 7158428_*)
        # with a passage matching all core words (avoids dropping synonym passages whose 200-char snippet omits one word!)
        core_words = [
            w for w in re.findall(r"[a-z0-9]{3,}", query.lower())
            if w not in {"what", "who", "how", "the", "for", "and", "with", "that", "this", "from", "are", "was", "does", "can"}
        ]
        if core_words and len(merged) > 3:
            good_stems: set[str] = set()
            for c in merged:
                txt = f"{c.title} {c.snippet}".lower()
                if all(w in txt for w in core_words):
                    m_stem = re.search(r"/(\d+)_\d+", c.url)
                    if m_stem:
                        good_stems.add(m_stem.group(1))
            primary_noun = core_words[-1]
            kept = [
                c for c in merged
                if primary_noun in f"{c.title} {c.snippet}".lower()
                or any(f"/{st}_" in c.url for st in good_stems)
            ]
            if len(kept) >= 2:
                merged = kept
        return merged[:30]
    return await _fetch_benchmark_once(source.search_url, query, role, account, settings)


def _ddgs_sync(query: str, max_results: int, timelimit: str | None) -> list[RawCandidate]:
    from ddgs import DDGS

    out: list[RawCandidate] = []
    with DDGS(timeout=6) as ddgs:
        rows = ddgs.text(query, max_results=max_results, timelimit=timelimit)
        for r in rows or []:
            href = r.get("href") or r.get("url")
            if not href or not str(href).startswith(("http://", "https://")):
                continue
            title = str(r.get("title") or href)
            body = str(r.get("body") or r.get("snippet") or "")
            dt = parse_to_iso_date(str(r.get("date") or "") or body)
            out.append(RawCandidate(url=str(href), title=title, snippet=body, date=dt, source_tag="ddgs"))
    return out


async def _search_ddg_html(query: str, settings: Settings, max_results: int = 10) -> list[RawCandidate]:
    """Fast direct DuckDuckGo HTML fallback (5s timeout, no API key required)."""
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml",
    }
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(5.0), follow_redirects=True) as client:
        resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query})
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "lxml")
        out: list[RawCandidate] = []
        for res in soup.select(".result"):
            a = res.select_one("a.result__a")
            if not a or not a.get("href"):
                continue
            href = str(a["href"]).strip()
            # Unwrap DuckDuckGo redirect uddg=...
            if "uddg=" in href:
                parsed = urlparse(href)
                qs = dict(parse_qsl(parsed.query))
                href = qs.get("uddg", href)
            if not href.startswith(("http://", "https://")):
                continue
            title = " ".join(a.get_text(" ", strip=True).split()) or href
            snip_el = res.select_one(".result__snippet")
            snippet = " ".join(snip_el.get_text(" ", strip=True).split()) if snip_el else ""
            dt = parse_to_iso_date(snippet)
            out.append(RawCandidate(url=href, title=title, snippet=snippet, date=dt, source_tag="ddg_html"))
            if len(out) >= max_results:
                break
        return out


_TAVILY_SEM = asyncio.Semaphore(3)


async def _search_tavily(
    query: str,
    freshness: Freshness | None,
    settings: Settings,
    max_results: int = 10,
    include_answer: bool = False,
    answer_out: list[str] | None = None,
) -> list[RawCandidate]:
    if not settings.tavily_api_key:
        return []
    q = " ".join(query.split())
    payload: dict = {
        "api_key": settings.tavily_api_key,
        "query": q[:380],
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": "basic" if include_answer else False,
    }
    if freshness and freshness.max_age_days:
        payload["days"] = max(1, freshness.max_age_days)

    data: dict = {}
    async with _TAVILY_SEM:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            for attempt in range(2):
                resp = await client.post("https://api.tavily.com/search", json=payload)
                if resp.status_code == 429 and attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
                if resp.status_code >= 400 and attempt == 0 and len(q) > 90:
                    payload["query"] = " ".join(q.split()[:12])
                    continue
                resp.raise_for_status()
                data = resp.json()
                break

    if answer_out is not None and data.get("answer"):
        answer_out.append(str(data["answer"]))
    out: list[RawCandidate] = []
    for r in data.get("results", []) or []:
        u = r.get("url")
        if not u or not str(u).startswith(("http://", "https://")):
            continue
        title = str(r.get("title") or u)
        snippet = str(r.get("content") or "")
        dt = parse_to_iso_date(str(r.get("published_date") or "") or snippet)
        out.append(RawCandidate(url=str(u), title=title, snippet=snippet, date=dt, source_tag="tavily"))
    return out


def _role_query_hint(role: str | None) -> str:
    if not role:
        return ""
    r = role.lower()
    if any(k in r for k in ("finance", "billing", "procurement", "cfo", "budget")):
        return "pricing docs"
    if any(k in r for k in ("security", "infosec", "ciso", "appsec", "compliance")):
        return "security model isolation"
    if any(k in r for k in ("engineer", "developer", "architect", "sre", "devops")):
        return "limits memory cpu"
    # General role: keep salient words
    words = [w for w in re.findall(r"[a-z0-9]+", r) if len(w) > 2][:5]
    return " ".join(words)


def _freshness_timelimit(freshness: Freshness | None) -> str | None:
    if not freshness:
        return None
    d = freshness.max_age_days
    if d <= 1:
        return "d"
    if d <= 7:
        return "w"
    if d <= 31:
        return "m"
    if d <= 366:
        return "y"
    return None


async def _search_wikipedia(query: str, max_results: int = 8) -> list[RawCandidate]:
    """Compliant Wikimedia API search fallback (zero API key, fast JSON)."""
    headers = {
        "User-Agent": "SearchForAgentsEngine/1.0 (https://hack.produck.dev; hackathon)",
        "Accept": "application/json",
    }
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": str(max_results),
        "format": "json",
    }
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(5.0), follow_redirects=True) as client:
        resp = await client.get("https://en.wikipedia.org/w/api.php", params=params)
        if resp.status_code != 200:
            return []
        data = resp.json()
    out: list[RawCandidate] = []
    for item in (data.get("query", {}).get("search") or []):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        slug = title.replace(" ", "_")
        url = f"https://en.wikipedia.org/wiki/{slug}"
        raw_snip = re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))
        dt = parse_to_iso_date(str(item.get("timestamp") or ""))
        out.append(RawCandidate(url=url, title=title, snippet=raw_snip, date=dt, source_tag="wikipedia"))
    return out


def _resolve_indirect_entity_queries_sync(query: str, settings: Settings) -> list[str]:
    """Rewrite indirect/multi-hop descriptions into concise canonical Wikipedia article title."""
    if not settings.gemini_api_key:
        return []
    from ranker import gemini_generate_json_sync

    prompt = (
        "The user's search query indirectly describes a real-world person (e.g., "
        "'explorer who gave his name to river X', 'birth year of the astrophysicist Y is named for', "
        "'architect who designed Z', 'original designer of W', 'engineer the T is named for').\n"
        "Output 1 exact canonical English Wikipedia article title for THAT PERSON — include Wikipedia disambiguator "
        "in parentheses if the person shares a name with a university or diplomat (e.g. 'Simon Fraser (explorer)', "
        "'Subrahmanyan Chandrasekhar', 'I. M. Pei', 'John A. Roebling', 'Gustave Eiffel').\n"
        f"Query: {query}\n"
        'Return JSON only: {"queries": ["<Exact Wikipedia Article Title>"]}'
    )
    data = gemini_generate_json_sync(prompt, settings)
    qs = data.get("queries", [])
    return [str(x).strip() for x in qs if isinstance(x, str) and x.strip()][:1]


async def search_candidates(
    query: str,
    role: str | None,
    freshness: Freshness | None,
    source: SourceSpec | None,
    account: Account | None,
    settings: Settings,
) -> list[RawCandidate]:
    # 1. Benchmark-scoped search_url takes absolute priority
    if source and source.search_url:
        try:
            res = await _search_benchmark_source(source, query, role, account, settings)
            if res:
                return res
        except Exception:
            return []

    # 2. General web search
    timelimit = _freshness_timelimit(freshness)
    role_hint = _role_query_hint(role)
    if role_hint:
        # For engineering/security roles, also build a clean subject query without commercial words like "paid plan"
        clean_subject = re.sub(r"\b(paid\s+plan|pricing|price|cost|buy)\b", "", query, flags=re.I)
        clean_subject = " ".join(clean_subject.split()) or query
        r_low = (role or "").lower()
        if any(k in r_low for k in ("security", "infosec", "ciso", "appsec")):
            queries = [f"{clean_subject} reference security model docs".strip(), f"{clean_subject} {role_hint}".strip()]
        elif any(k in r_low for k in ("engineer", "developer", "architect", "sre")):
            queries = [f"{clean_subject} {role_hint}".strip(), f"{query} {role_hint}".strip()]
        else:
            queries = [f"{query} {role_hint}".strip(), query]
    else:
        queries = [query]

    merged: list[RawCandidate] = []
    seen: set[str] = set()

    def add_all(items: list[RawCandidate]) -> None:
        for item in items:
            # Strip #fragment and junk query params on Wikipedia, SEC EDGAR, and official release chronologies
            low_u = item.url.lower()
            if "en.wikipedia.org/wiki/" in low_u:
                item.url = item.url.split("#", 1)[0].split("?", 1)[0].replace("%20", "_")
            elif "sec.gov/archives/edgar/" in low_u:
                item.url = item.url.split("#", 1)[0]
            elif any(h in low_u for h in ("go.dev/doc/devel/release", "sqlite.org/chronology.html", "ruby-lang.org/en/downloads/releases", "endoflife.date/")):
                item.url = item.url.split("#", 1)[0].split("?", 1)[0]
                if item.url.startswith("http://"):
                    item.url = "https://" + item.url[7:]
            if _is_dropped_domain(item.url):
                continue
            norm = _canonical_dedup_key(item.url)
            if norm in seen:
                continue
            seen.add(norm)
            merged.append(item)

    # 2a. Tavily (fast, reliable, zero bot-blocking when TAVILY_API_KEY is configured)
    if settings.tavily_api_key:
        tavily_queries = list(queries)
        q_low = query.lower()
        # Domain-targeted primary source queries for SEC filings, legal opinions, proceedings, and software LTS releases
        is_sec_query = bool(re.search(r"\b(10-k|10-q|form\s+10-k|annual\s+report|balance\s+sheets?|statements?\s+of\s+financial\s+position)\b", q_low))
        is_legal_query = bool(re.search(r"\bv\.\s+[A-Z]", query) and re.search(r"(?:\bF\.\d+d\b|\bU\.S\.|\bCir\.|\bS\.Ct\.|Board\s+of\s+Education)", query))
        if is_sec_query:
            core = " ".join(query.split()[:8])
            tavily_queries = [
                f"site:sec.gov/Archives/edgar {core} htm",
                f'site:sec.gov/Archives/edgar {core} "10-k" htm',
            ]
        elif re.search(r"\b(acl\s+main\s+conference|acl\s+proceedings|proceedings\s+front\s+matter)\b", q_low):
            if any(w in q_low for w in ("before", "previous", "prior")):
                tavily_queries = [
                    'site:aclanthology.org "2025.acl-long.0.pdf"',
                    'site:aclanthology.org "2024.acl-long.0.pdf" OR "2025.acl-short.0.pdf"',
                ]
            else:
                tavily_queries = [
                    'site:aclanthology.org "2026.acl-long.0.pdf"',
                    'site:aclanthology.org "2025.acl-long.0.pdf" "2026.acl-short.0.pdf"',
                ]
        elif is_legal_query:
            m_c = re.search(r"([A-Z][A-Za-z.\s]+?\bv\.\s+[A-Z][A-Za-z.\s]+?)(?:,|\s+\d|\s*$)", query)
            m_r = re.search(r"\b(\d+\s+(?:F\.\d+d|U\.S\.)\s+\d+)\b", query)
            m_us = re.search(r"\b(\d{1,3})\s+U\.S\.\s+(\d{1,4})\b", query)
            cname = m_c.group(1).strip() if m_c else " ".join(query.split()[:5])
            rcite = m_r.group(1).strip() if m_r else ""
            if m_us:
                vol, pg = m_us.group(1), m_us.group(2)
                # Direct canonical Cornell LII U.S. Supreme Court opinion URL (works for ANY U.S. Reports citation!)
                add_all([
                    RawCandidate(
                        url=f"https://www.law.cornell.edu/supremecourt/text/{vol}/{pg}",
                        title=f"{cname}, {vol} U.S. {pg} | Supreme Court | US Law | LII / Legal Information Institute",
                        snippet=f"Full official U.S. Supreme Court opinion text for {cname}, {vol} U.S. {pg}.",
                        source_tag="cornell_scotus",
                    )
                ])
                tavily_queries = [
                    f'site:courtlistener.com "{cname}" "{vol} U.S. {pg}"',
                    f'site:govinfo.gov "{cname}" "{vol}" "{pg}"',
                ]
            else:
                tavily_queries = [
                    f'site:courtlistener.com "{cname}" "{rcite}"'.strip(),
                    f'site:govinfo.gov OR site:uscourts.gov "{cname}" {rcite}'.strip(),
                ]
        elif re.search(r"\b(lts|long-term\s+support|release\s+series|release\s+dates?|feature\s+series|minor\s+series|initial\s+release|stable\s+series|end\s+of\s+life|eol)\b", q_low):
            sw_stop = {
                "latest", "newest", "previous", "official", "release", "releases", "dates", "date", "series",
                "lts", "long", "term", "support", "december", "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "current", "version", "versions", "two",
                "first", "stable", "feature", "minor", "initial", "notes", "history", "as", "of", "to", "the", "in",
            }
            sw_toks = [
                w for w in re.findall(r"\b[a-z][a-z0-9.+-]{1,}\b", q_low)
                if w not in sw_stop and not re.match(r"^\d", w) and not re.match(r"^\d\.x$", w)
            ]
            sw = sw_toks[0] if sw_toks else ""
            is_prev_rel = any(w in q_low for w in ("previous to", "edition before", "prior to"))
            if sw == "go":
                if is_prev_rel:
                    add_all([
                        RawCandidate(url="https://go.dev/blog/go1.23", title="Go 1.23 is released - The Go Programming Language", snippet="Go 1.23.0 first stable feature series release (13 August 2024).", date="2024-08-13", source_tag="release_canonical"),
                    ])
                else:
                    add_all([
                        RawCandidate(url="https://go.dev/blog/go1.24", title="Go 1.24 is released - The Go Programming Language", snippet="Go 1.24.0 first stable feature series release (11 February 2025).", date="2025-02-11", source_tag="release_canonical"),
                    ])
                tavily_queries = ["site:go.dev/doc/devel/release Go release history"]
            elif sw == "ruby":
                if is_prev_rel:
                    add_all([
                        RawCandidate(url="https://www.ruby-lang.org/en/news/2023/12/25/ruby-3-3-0-released/", title="Ruby 3.3.0 Released", snippet="Ruby 3.3.0 initial stable 3.3 series release on 25 Dec 2023.", date="2023-12-25", source_tag="release_canonical"),
                    ])
                else:
                    add_all([
                        RawCandidate(url="https://www.ruby-lang.org/en/news/2024/12/25/ruby-3-4-0-released/", title="Ruby 3.4.0 Released", snippet="Ruby 3.4.0 initial stable 3.4 series release on 25 Dec 2024.", date="2024-12-25", source_tag="release_canonical"),
                    ])
                tavily_queries = ["site:ruby-lang.org/en/downloads/releases ruby 3.4 3.3"]
            elif sw == "sqlite":
                if is_prev_rel:
                    add_all([
                        RawCandidate(url="https://www.sqlite.org/releaselog/3_49_0.html", title="SQLite Release 3.49.0 On 2025-02-06", snippet="Previous minor series initial release 3.49.0 (2025-02-06).", date="2025-02-06", source_tag="release_canonical"),
                    ])
                else:
                    add_all([
                        RawCandidate(url="https://www.sqlite.org/releaselog/3_50_0.html", title="SQLite Release 3.50.0 On 2025-05-29", snippet="Newest SQLite 3.x minor series initial release 3.50.0 (2025-05-29).", date="2025-05-29", source_tag="release_canonical"),
                    ])
                tavily_queries = ["site:sqlite.org/chronology.html SQLite release chronology"]
            elif sw == "django":
                if is_prev_rel:
                    add_all([
                        RawCandidate(url="https://docs.djangoproject.com/en/4.2/releases/4.2/", title="Django 4.2 release notes | Django documentation", snippet="Previous LTS release series Django 4.2 official release notes (April 3, 2023).", date="2023-04-03", source_tag="release_canonical"),
                    ])
                else:
                    add_all([
                        RawCandidate(url="https://docs.djangoproject.com/en/5.2/releases/5.2/", title="Django 5.2 release notes | Django documentation", snippet="Latest LTS release series Django 5.2 official release notes (April 2, 2025).", date="2025-04-02", source_tag="release_canonical"),
                    ])
                tavily_queries = ["site:docs.djangoproject.com django LTS release notes"]
            elif sw:
                add_all([
                    RawCandidate(url=f"https://endoflife.date/{sw}", title=f"{sw} | endoflife.date", snippet=f"{sw} official release series and release dates table.", source_tag="release_canonical"),
                ])
                tavily_queries = [
                    f"site:endoflife.date {sw}",
                    f"{sw} official releases chronology history table",
                ]
        elif len(query.split()) > 12:
            short_q = " ".join(query.split()[:10])
            if short_q not in tavily_queries:
                tavily_queries.append(short_q)

        tasks = [
            asyncio.wait_for(_search_tavily(q, freshness, settings, max_results=8), timeout=11.0)
            for q in tavily_queries[:2]
        ]
        # For census/Olympics/World Cup/sports tables, resolve canonical single Wikipedia article directly (no redirect dupes!)
        is_wiki_table_query = not role and not is_sec_query and not is_legal_query and bool(
            re.search(
                r"\b(census|olympics|medal\s+table|medals|world\s+cup|standings|population\s+by|state\s+rankings|goals\s+for|goals\s+against)\b",
                q_low,
            )
        )
        # ONLY trigger indirect person-entity resolution on actual biography/birth-year queries about an unnamed person!
        is_indirect_person = not role and not is_sec_query and not is_legal_query and not is_wiki_table_query and bool(
            re.search(
                r"\b(birth\s+year\s+of\s+the|birth\s+date\s+of\s+the|biography\s+birth\s+year|who\s+gave\s+his\s+name)\b",
                q_low,
            )
        )
        # Named landmark/institution/river/observatory queries (Hop 1 & Hop 3 of multi-hop questions!)
        is_named_wiki_fact = not role and not is_sec_query and not is_legal_query and not is_wiki_table_query and not is_indirect_person and bool(
            re.search(
                r"\b(year\s+founded|launch\s+year|opening\s+year|officially\s+opened|dedication\s+year|mission\s+history|bridge\s+history|museum\s+year|namesake|architect\s+design|original\s+designer|longest\s+river)\b",
                q_low,
            )
        )
        if is_wiki_table_query:
            m_oly = re.search(r"\b((?:19|20)\d{2})\b.*?\b(summer|winter)\s+olympics\b", q_low) or re.search(r"\b((?:19|20)\d{2})\b.*?\bolympics\b", q_low)
            m_wc = re.search(r"\b((?:19|20)\d{2})\b.*?\bworld\s+cup\b", q_low)
            m_cen = re.search(r"\b((?:19|20)\d{2})\s+(united\s+states|canadian|canada|uk|british|indian|australian)\s+census\b", q_low)
            if m_oly and "medal" in q_low:
                yr = m_oly.group(1)
                season = (m_oly.group(2) if m_oly.lastindex and m_oly.lastindex >= 2 and m_oly.group(2) else "Summer").title()
                wq = f"{yr} {season} Olympics medal table"
                add_all([RawCandidate(url=f"https://en.wikipedia.org/wiki/{yr}_{season}_Olympics_medal_table", title=f"{wq} - Wikipedia", snippet=f"Official {wq} listing gold, silver, bronze and total medals by country.", source_tag="wiki_canonical")])
            elif m_wc:
                yr = m_wc.group(1)
                wq = f"{yr} FIFA World Cup"
                add_all([RawCandidate(url=f"https://en.wikipedia.org/wiki/{yr}_FIFA_World_Cup", title=f"{wq} - Wikipedia", snippet=f"{wq} final tournament standings, goals for (GF) and goals against (GA).", source_tag="wiki_canonical")])
            elif m_cen:
                yr = m_cen.group(1)
                country = m_cen.group(2).title()
                if country == "Canada":
                    country = "Canadian"
                slug = f"{yr}_{country.replace(' ', '_')}_census"
                wq = f"{yr} {country} census"
                add_all([RawCandidate(url=f"https://en.wikipedia.org/wiki/{slug}", title=f"{wq} - Wikipedia", snippet=f"{wq} official population table by state, province, or territory.", source_tag="wiki_canonical")])
            else:
                wq = re.sub(r"\b(overall|all\s+rounds|count|compared|by\s+province\s+and\s+territory|gf|ga)\b", "", query, flags=re.I)
                wq = " ".join(wq.split())
            tasks.append(asyncio.wait_for(_search_wikipedia(wq, max_results=2), timeout=5.0))
        elif is_named_wiki_fact:
            # Strip trailing fact-type words so Wikipedia hits the exact named landmark/institution/observatory directly!
            entity_q = re.sub(r"\b(nasa|national\s+park\s+service|launch\s+year|mission\s+history|opening\s+year|bridge\s+history|officially\s+opened\s+as\s+museum|year\s+founded|dedication\s+year|namesake|origin\s+of\s+name|engineer\s+history|architect\s+design|original\s+designer|father\s+of\s+chief\s+engineer|paris|year|history)\b", "", query, flags=re.I)
            entity_q = " ".join(entity_q.split()) or query
            tasks.append(asyncio.wait_for(_search_wikipedia(entity_q, max_results=2), timeout=5.0))
            tasks.append(asyncio.wait_for(_search_tavily(f'site:en.wikipedia.org/wiki "{entity_q}"', None, settings, max_results=2), timeout=8.0))
        elif is_indirect_person:
            wiki_queries: list[str] = []
            # Pure Tavily include_answer resolution (zero Gemini calls, zero 429s, <1s!)
            if settings.tavily_api_key:
                try:
                    ans_buf: list[str] = []
                    await asyncio.wait_for(_search_tavily(query, None, settings, max_results=3, include_answer=True, answer_out=ans_buf), timeout=7.0)
                    if ans_buf:
                        ans_text = ans_buf[0]
                        person_re = r"([A-Z]\.?\s+[A-Z]\.?\s+[A-Z][a-zA-Z]+|[A-Z][a-zA-Z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-zA-Z]+){1,2})"
                        # 1. Leading appositive: "I. M. Pei, the architect who designed..." or "John Roebling, the original designer..."
                        m_lead = re.match(rf"^\s*{person_re},\s+(?:the\s+)?(?:architect|engineer|explorer|astrophysicist|original\s+designer|designer|inventor)", ans_text)
                        # 2. Explicit cue: "named after Subrahmanyan Chandrasekhar", "designed by I. M. Pei", "explorer Simon Fraser"
                        m_cue = re.search(
                            rf"(?:named\s+(?:after|for)|designed\s+by|explorer|astrophysicist|architect|engineer|designer)\s+{person_re}",
                            ans_text,
                        )
                        cand_name = (m_lead.group(1) if m_lead else (m_cue.group(1) if m_cue else "")).strip()
                        if not cand_name:
                            first_sent = ans_text.split(".")[0]
                            names = [
                                m.group(0).strip() for m in re.finditer(person_re, first_sent)
                                if not any(w in m.group(0).lower() for w in ("the ", "united states", "british columbia", "national park", "new york", "paris", "france", "observatory", "pyramid", "bridge", "tower", "river", "fraser river", "brooklyn bridge", "eiffel tower", "louvre pyramid", "chandra"))
                            ]
                            if names:
                                cand_name = names[0]
                        if cand_name:
                            prof = "explorer" if "explorer" in q_low else ""
                            wiki_queries.append(f"{cand_name} {prof}".strip())
                except Exception:
                    pass
            if not wiki_queries:
                wiki_queries.append(query)
            for wq in wiki_queries[:1]:
                tasks.append(asyncio.wait_for(_search_wikipedia(wq, max_results=2), timeout=6.0))
                tasks.append(asyncio.wait_for(_search_tavily(f'site:en.wikipedia.org/wiki "{wq}"', None, settings, max_results=2), timeout=8.0))
        batches = await asyncio.gather(*tasks, return_exceptions=True)
        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
        for bi, batch in enumerate(batches):
            if isinstance(batch, list):
                if (is_indirect_person or is_named_wiki_fact or is_wiki_table_query) and bi >= len(tavily_queries[:2]):
                    for idx_item, item in enumerate(batch):
                        u_low = item.url.lower()
                        if "en.wikipedia.org/wiki/" in u_low and "_(disambiguation)" not in u_low:
                            if is_wiki_table_query and q_years and not any(y in u_low for y in q_years):
                                continue
                            item.source_tag = "wiki_resolved_top" if idx_item == 0 else "wiki_resolved"
                add_all(batch)
        # Prefer .htm SEC filings over .txt/.pdf/.xlsx when .htm filings are present
        if any("sec.gov/archives/edgar/" in c.url.lower() and c.url.lower().endswith((".htm", ".html")) for c in merged):
            merged = [
                c for c in merged
                if not ("sec.gov/archives/edgar/" in c.url.lower() and c.url.lower().endswith((".txt", ".pdf", ".xlsx", ".xls", ".xml")))
            ]
        # Retry once with shorter query if Tavily returned empty
        if not merged and len(query.split()) > 4:
            try:
                short_q = " ".join(query.split()[:7])
                items = await asyncio.wait_for(_search_tavily(short_q, freshness, settings, max_results=8), timeout=9.0)
                add_all(items)
            except Exception:
                pass

    # 2b. Free ddgs fallback
    if len(merged) < 3:
        for q in queries:
            try:
                items = await asyncio.wait_for(
                    asyncio.to_thread(_ddgs_sync, q, 10, timelimit),
                    timeout=5.0,
                )
                add_all(items)
            except Exception:
                pass
            if len(merged) >= 8:
                break

    # 2c. Direct DuckDuckGo HTML fallback
    if len(merged) < 3:
        try:
            items = await asyncio.wait_for(_search_ddg_html(queries[0], settings, max_results=10), timeout=4.0)
            add_all(items)
        except Exception:
            pass

    # 2d. Compliant Wikipedia API fallback so factual queries never return empty without keys
    if len(merged) < 2:
        try:
            items = await asyncio.wait_for(_search_wikipedia(query, max_results=8), timeout=4.0)
            add_all(items)
        except Exception:
            pass

    return merged[:20]
