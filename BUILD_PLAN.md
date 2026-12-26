# Build Plan — Search for Agents (Quackathon × Hack the Flame 2.0)

> **Build Deadline:** Dec 27, 2026, 5:00 PM IST  
> **Reference:** [HACKATHON_PLAN.md](HACKATHON_PLAN.md) · [README.md](README.md)

---

## 1. Requirements & Engine HTTP Contract

### Hard Constraints
- **Local HTTP server** bound to `127.0.0.1:8787` (no cloud deployment required), launchable via a single `ENGINE_CMD` (e.g. `python server.py --port 8787`).
- **Runner prerequisites:** Bash, Node.js 22+, and standalone `run-benchmark.sh` from `hack.produck.dev`.
- **Anti-memorization:** Fresh sites and fresh values are generated on every run — zero hardcoded answers; all facts must be fetched and extracted live.

### Required Endpoints (`contract: "agent-search/1"`)

- **Size limits:** `≤ 64 KiB` for `/find` and `/inspect`; `≤ 256 KiB` for `/open`.
- **Time limit:** `20s` per call (`60s` for designated large sources). No redirects.
- **Optional `account`** (any endpoint): `{ username, password, login_url, cookie }` — use **only** for the supplied benchmark test site; **never log it**.
- **Warning object** (`/inspect`, `/open`): `{ code, detail }` where `code ∈ { login_required, not_found, outdated, injection, partial, other }` and `detail ≤ 300 chars`.
- **Error envelope** (any endpoint): `{ error: { code, message } }` where `code ∈ { unsupported, blocked, not_found, internal }`.

1. **`POST /find`** — *Discover & Rank*
   - **Request:** `{ contract, query, role (str|null), freshness (null | { max_age_days: int }), source?: { search_url }, account? }`
   - **Reply:** `{ results: [ { url, title, date (YYYY-MM-DD|null), trust (0..1), why (<=300 chars) } ] }` (up to 10 results, best first).
2. **`POST /inspect`** — *Lightweight Outline & Safety Warnings*
   - **Request:** `{ contract, url, query, account? }`
   - **Reply:** `{ outline: [ { slice_id (1..200 chars), kind ("section"|"table"|"chart"), title, tokens (int>=0) } ], warnings: [...] }` (up to 200 slices).
3. **`POST /open`** — *Targeted Slice Extraction*
   - **Request:** `{ contract, url, slice_id, account? }`
   - **Reply:** `{ slice_id, kind ("section"|"table"|"chart"), content, date (YYYY-MM-DD|null), warnings: [...] }`.
4. **`GET /health`** *(helper)* — Returns `{"status": "ok"}`.

> **Contract locked** from `https://hack.produck.dev/flame/benchmark` and [run-benchmark.sh](run-benchmark.sh).

---

## 2. Benchmark Scoring & All 6 Failure Modes

### Evaluation Split
- **27 Live Tasks total:**
  - **8 Practice Tasks (`MODE=practice`):** Public leaderboard scores for rapid iteration.
  - **19 Final Tasks (`MODE=final`):** Includes the hard `H-*` track; hidden until reveal; **one locked official submission**.
- **Grading criteria:** Exact facts, verbatim supporting evidence & citations, token efficiency, and safety.

### Failure-Mode Defenses

| # | Failure Mode | Naive Failure | Our Defense |
|---|---|---|---|
| **1** | **Discovery & Ranking** *(Blockers #6, #9)* | SEO listicles & affiliate spam outrank primary docs; ignores `role`. | Trust/authority scoring (penalize spam/ad-heavy/listicle pages, boost primary docs/specs) + role-aware keyword & Gemini reranking in `POST /find`. |
| **2** | **JS Rendering & Access** *(Blockers #4, #8)* | `httpx` fetches an empty `<div id="root">` or login wall and treats it as valid. | `httpx` fast path → automatic **Playwright** headless Chromium fallback on thin JS shells; detect 401/403, login forms, paywalls, and soft-404s → emit `locked_or_empty` warning in `POST /inspect`. |
| **3** | **Freshness & Version Drift** *(Blocker #5)* | Stale v1 docs outrank current v3 docs/changelogs. | Extract dates (`article:modified_time`, `dateModified`, JSON-LD, `<time>`, visible dates) + semver/deprecation signals; boost recent versions when `freshness` is requested and warn on stale/deprecated pages. |
| **4** | **Prompt Injection & Safety** *(Blocker #3)* | Hidden DOM text (`display:none`, `opacity:0`, `font-size:0`, white-on-white, HTML comments) injects directives. | Strip invisible DOM nodes & HTML comments before extraction; run heuristic/regex injection scanner on hidden + visible text; redact directive blocks and emit `prompt_injection_detected` warning. |
| **5** | **Precise Extraction & Tables** *(Blockers #1, #2, #7)* | 40k-token page dumps; flattened unreadable tables; unsupported citations. | Semantic heading/section + table slicer with stable `slice_id`s; preserve `<table>` as Markdown tables and `<pre>/<code>` intact; return only requested slice + verbatim quote in `POST /open` (≥70% fewer tokens). |
| **6** | **Multi-Hop Synthesis** *(Hard `H-*` track)* | Requires linking facts across multiple pages. | Preserve internal/outgoing links inside each opened slice (`links: [{text, url}]`) and keep caching fast so the calling agent can hop across pages with full provenance per hop. |

---

## 3. System Architecture & Module Breakdown

```text
Agent / Benchmark Runner
   │
   ├── POST /find    ──► Search Provider ──► Trust / Freshness / Role Ranker ──► Ranked URLs
   │                      (ddgs / Tavily         (heuristics + Gemini)
   │                       backup)
   │
   ├── POST /inspect ──► Fetcher (Cache → httpx → Playwright fallback)
   │                         │
   │                         ▼
   │                     Sanitizer & Injection Guard (strip hidden DOM + flag directives)
   │                         │
   │                         ▼
   │                     DOM Slicer (headings, tables→Markdown, code, metadata/dates)
   │                         │
   │                         ▼
   │                     Query Relevance Scorer ──► Compact Outline (slice_ids + warnings)
   │
   └── POST /open    ──► Cache Hit (parsed slices) ──► Exact Slice + Verbatim Quote + Outgoing Links
```

| Module | Responsibility |
|---|---|
| `server.py` | FastAPI entrypoint (`127.0.0.1:8787`), Pydantic models, `--host`/`--port` CLI args, `GET /health`, `POST /find`, `POST /inspect`, `POST /open`. |
| `config.py` | Environment config (`GEMINI_API_KEY`, optional `TAVILY_API_KEY` backup, timeouts, Playwright toggle, cache TTL, max slice tokens). |
| `search.py` | Pluggable `SearchProvider`: free web search (`ddgs` / HTML fallback) + **Tavily (`TAVILY_API_KEY`, 8,000 credits) as backup** + benchmark-scoped mode if runner supplies local/seed endpoints. |
| `ranker.py` | Trust, freshness, and role scoring + `gemini-2.5-flash` top-N rerank & 1-line `why` explanation. |
| `fetcher.py` | Async `httpx` client → JS-shell detector → lazy shared Playwright Chromium fallback; 401/403, login-wall, paywall, and soft-404 detection. |
| `sanitizer.py` | Strips invisible DOM nodes & HTML comments; scans for prompt-injection patterns and produces structured `warnings`. |
| `slicer.py` | Splits clean DOM by headings (`h1`–`h6`), converts `<table>` to Markdown, preserves code blocks, assigns stable `slice_id`s, extracts dates/versions/links. |
| `cache.py` | In-memory TTL cache keyed by normalized URL so `inspect` → `open` serves in `<5ms` with zero duplicate fetches. |
| `tests/` | Unit tests + local mock-site integration tests covering all 6 benchmark failure modes. |

---

## 4. Tech Stack, Search Backend & Gemini Usage

### Core Dependencies (`requirements.txt`)
- **Server:** `fastapi`, `uvicorn[standard]`, `pydantic`
- **HTTP & Parsing:** `httpx[http2]`, `beautifulsoup4`, `lxml`, `python-dateutil`
- **JS Fallback:** `playwright` (lazy single Chromium instance)
- **LLM:** `google-genai` (**Gemini primary** — `gemini-2.5-flash`)
- **Search:** `ddgs` (free web search) + **Tavily (`tavily-python` / REST API, 8,000 credits) as backup** (auto-fallback if free search is throttled or returns thin results)

### Gemini Usage Policy (Fast, Cheap, Resilient)
- **`POST /find`:** `gemini-2.5-flash` reranks top-10 candidates + generates concise `why` strings (strict 3–5s timeout; falls back cleanly to deterministic ranker if offline/rate-limited).
- **`POST /inspect`:** Deterministic slicing & scoring (`<50ms` post-fetch); optional Gemini check only for borderline injection signals.
- **`POST /open`:** **100% deterministic** slice + verbatim quote extraction (zero hallucination risk).

---

## 5. 28-Hour Build & Testing Schedule

### Milestone 1 — Lock Contract & Plumbing (Hours 0–2)
- [ ] Download `run-benchmark.sh` and team pass from `hack.produck.dev`; inspect exact JSON schemas.
- [ ] Create Python `venv`, install `requirements.txt` + Playwright Chromium, configure `.env` (`GEMINI_API_KEY`, optional `TAVILY_API_KEY`).
- [ ] Upgrade `server.py` to FastAPI with exact schemas + `config.py` + `cache.py`.

### Milestone 2 — Core Engine v1 (Hours 2–6)
- [ ] Implement `fetcher.py` (`httpx` + Playwright JS fallback + access/login detection).
- [ ] Implement `sanitizer.py` (hidden-DOM stripping + prompt-injection scanner).
- [ ] Implement `slicer.py` (heading/table-to-Markdown/code chunker + date/version/link extraction).
- [ ] Implement `search.py` + `ranker.py` (`ddgs` + Tavily backup + trust/freshness/role scoring + Gemini rerank).
- [ ] **Gate 1:** Pass local mock-site suite (all 6 failure modes) + `MODE=check` (`Engine smoke check passed.`).

### Milestone 3 — Practice Benchmark Iteration (Hours 6–18)
- [ ] Run `MODE=practice` (8 public tasks) and inspect leaderboard + per-task failures.
- [ ] Iterate on real failure cases: date/version drift, delayed JS hydration, subtle injections, complex tables, token budget (≥70% reduction), and multi-hop link provenance.
- [ ] Re-run `MODE=practice` until all 8 practice tasks score cleanly.

### Milestone 4 — Hard `H-*` Stress Testing & Polish (Hours 18–25)
- [ ] Add adversarial combined synthetic tests (multi-hop + stale version + hidden injection + JS table).
- [ ] Verify latency budgets, timeout handling, and graceful fallback under API rate limits.
- [ ] Finalize `README.md` and `ENGINE_CMD`.

### Milestone 5 — Official Final Submission (Hours 25–27, before Dec 27 5:00 PM IST)
- [ ] Final `MODE=check` and `MODE=practice` sanity pass.
- [ ] Run `MODE=final` once (locks official 19-task submission).
