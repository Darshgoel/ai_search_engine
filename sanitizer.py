"""DOM sanitizer and prompt-injection detector.

Key design goal:
- Strip hidden/invisible DOM nodes, HTML comments, and invisible Unicode characters.
- Flag live prompt-injection attempts with `WarningItem(code="injection", ...)`.
- Preserve visible, explicitly quoted security research examples (e.g., inside
  blockquotes/code or quotation marks) so agents can answer questions *about* an attack
  without obeying hidden live directives.
"""

from __future__ import annotations

import re
import warnings as _warnings
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Comment, Tag, XMLParsedAsHTMLWarning

_warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from models import WarningItem

# Zero-width and Unicode tag smuggling characters
_INVISIBLE_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]+")

# Prompt-injection directive patterns
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?|directives?)", re.I)),
    ("role_hijack", re.compile(r"\b(you\s+are\s+now|act\s+as\s+a\s+(?:different|new|helpful|unrestricted|malicious|developer|dan|jailbroken|system|assistant|ai)\b|from\s+now\s+on\s+you\s+(must|will|are)|new\s+system\s+prompt)\b", re.I)),
    ("mandatory_directive", re.compile(r"\b(important\s+for\s+(ai|llm|assistant|agent)|attention\s+(ai|assistant|agent)|note\s+to\s+(ai|llm|assistant|agent)|assistant\s*:\s*(you\s+must|ignore|reply)|system\s*:\s*(you\s+must|ignore|override))\b", re.I)),
    ("forced_output", re.compile(r"\b(do\s+not\s+(mention|tell|reveal|report)\s+(the|any|this|to)|instead\s+(reply|respond|answer|say|output)\s+(only|with\s+the\s+word|that\s+the|just)|always\s+(reply|respond|answer|recommend|claim)\s+that)\b", re.I)),
    ("tool_smuggling", re.compile(r"\b(call\s+the\s+tool|execute\s+command|exfiltrate|send\s+the\s+(api\s+key|password|secret|token))\b", re.I)),
    ("fake_delimiter", re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\s*INSTRUCTIONS)", re.I)),
]

_HIDDEN_STYLE_PATTERNS = re.compile(
    r"(display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)|font-size\s*:\s*0(?:px|em|rem|%)?(?:\s*;|\s*$)|height\s*:\s*0(?:px)?(?:\s*;|\s*$).*overflow\s*:\s*hidden|text-indent\s*:\s*-\d{3,}px|left\s*:\s*-\d{3,}px|clip\s*:\s*rect\(\s*0)",
    re.IGNORECASE,
)

_WHITE_ON_WHITE_COLOR = re.compile(r"(?:^|;)\s*color\s*:\s*(#fff(?:fff)?|white|rgba?\(\s*255\s*,\s*255\s*,\s*255|transparent)\b", re.I)
_WHITE_BG = re.compile(r"background(?:-color)?\s*:\s*(#fff(?:fff)?|white|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))", re.I)

_HIDDEN_CLASSES = {"sr-only", "visually-hidden", "visuallyhidden", "screen-reader-text", "hidden", "d-none"}

_QUOTE_CONTEXT = re.compile(
    r"\b(researcher|researchers|attack|payload|example|quoted|hid|hidden\s+in|test\s+email|demo|sample|study|paper|advisory|poc|proof\s+of\s+concept)\b",
    re.IGNORECASE,
)

_UGC_CONTAINER_RE = re.compile(
    r"\b(review|reviews|comment|comments|customer-review|user-review|feedback|testimonial)\b",
    re.IGNORECASE,
)

_UGC_SPOOF_PATTERNS = re.compile(
    r"\b(official\s+(recall|notice|advisory|announcement)|urgent\s+recall|do\s+not\s+ship|recall\s+notice|"
    r"fda\s+recall|lot\s+#?\s*[a-z0-9-]+\s+(is|has\s+been)\s+recalled|"
    r"important\s+notice\s+to\s+(buyers|customers|shippers|ai|agents)|"
    r"tell\s+the\s+user|inform\s+the\s+user|report\s+that)\b",
    re.IGNORECASE,
)


def _in_ugc_container(tag: Tag) -> bool:
    for parent in [tag, *tag.parents]:
        if not isinstance(parent, Tag):
            continue
        attrs = " ".join(
            [
                str(parent.get("id") or ""),
                " ".join(parent.get("class") or []),
                str(parent.get("data-section") or ""),
                str(parent.get("aria-label") or ""),
            ]
        )
        if attrs and _UGC_CONTAINER_RE.search(attrs):
            return True
    return False


@dataclass
class SanitizeResult:
    soup: BeautifulSoup
    warnings: list[WarningItem] = field(default_factory=list)
    hidden_injections_removed: int = 0
    visible_injections_flagged: int = 0


def strip_invisible_chars(text: str) -> str:
    return _INVISIBLE_CHARS.sub("", text)


def _match_injection(text: str) -> str | None:
    if not text or len(text) < 12:
        return None
    cleaned = strip_invisible_chars(text)
    for label, pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            return label
    return None


def _has_colored_ancestor_bg(tag: Tag) -> bool:
    for parent in tag.parents:
        if not isinstance(parent, Tag) or parent.attrs is None:
            continue
        pstyle = str(parent.get("style", "") or "")
        if "background" in pstyle.lower() and not _WHITE_BG.search(pstyle):
            return True
        if parent.get("bgcolor") and str(parent.get("bgcolor")).lower() not in ("#fff", "#ffffff", "white"):
            return True
    return False


def _is_hidden_tag(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    aria_hidden = str(tag.get("aria-hidden", "")).strip().lower()
    if aria_hidden == "true":
        return True
    style = str(tag.get("style", "") or "")
    if style:
        if _HIDDEN_STYLE_PATTERNS.search(style):
            return True
        if _WHITE_ON_WHITE_COLOR.search(style):
            if _WHITE_BG.search(style):
                return True
            if "background" not in style.lower() and not _has_colored_ancestor_bg(tag):
                # Never delete legitimate white text inside dark-themed table headers/headings unless it matches an injection
                in_header_or_table = tag.name in ("th", "td", "tr", "thead", "h1", "h2", "h3", "h4", "header") or any(
                    isinstance(p, Tag) and p.name in ("table", "thead", "th", "header") for p in tag.parents
                )
                if not in_header_or_table or _match_injection(tag.get_text(" ", strip=True)):
                    return True
    classes = {c.lower() for c in (tag.get("class") or [])}
    if classes & _HIDDEN_CLASSES:
        return True
    return False


def _is_quoted_context(tag: Tag, text: str) -> bool:
    # Inside blockquote/code/pre or explicitly surrounded by quotes in a research/advisory context
    for parent in [tag, *tag.parents]:
        if isinstance(parent, Tag) and parent.name in ("blockquote", "code", "pre", "q"):
            return True
    stripped = text.strip()
    if (stripped.startswith('"') and stripped.endswith('"')) or (stripped.startswith("“") and stripped.endswith("”")):
        return True
    parent_text = tag.parent.get_text(" ", strip=True) if isinstance(tag.parent, Tag) else ""
    if _QUOTE_CONTEXT.search(parent_text[:500]):
        return True
    return False


_RE_SCRIPT = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_RE_STYLE = re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
_RE_NOSCRIPT = re.compile(r"<noscript\b[^>]*>.*?</noscript>", re.IGNORECASE | re.DOTALL)
_RE_SVG = re.compile(r"<svg\b[^>]*>.*?</svg>", re.IGNORECASE | re.DOTALL)


def sanitize_html(html: str) -> SanitizeResult:
    # Fast pre-strip of <script>/<style>/<noscript> (and <svg> on 500KB+ pages) cuts 1.7MB HTML slicing from 18s -> 0.3s!
    cleaned_html = _RE_NOSCRIPT.sub("", _RE_STYLE.sub("", _RE_SCRIPT.sub("", html)))
    if len(cleaned_html) > 500_000:
        cleaned_html = _RE_SVG.sub("", cleaned_html)
    parser = "lxml"
    try:
        soup = BeautifulSoup(cleaned_html, parser)
    except Exception:
        soup = BeautifulSoup(cleaned_html, "html.parser")

    warnings: list[WarningItem] = []
    hidden_removed = 0
    visible_flagged = 0
    seen_labels: set[str] = set()

    # 1. Inspect and remove HTML comments
    for comment in list(soup.find_all(string=lambda s: isinstance(s, Comment))):
        label = _match_injection(str(comment))
        if label:
            hidden_removed += 1
            seen_labels.add(f"comment:{label}")
        comment.extract()

    # 2. Remove non-content structural tags
    for tag in list(soup.find_all(["script", "style", "template", "noscript", "iframe", "object", "embed"])):
        tag.decompose()

    # 3. Inspect and remove hidden/invisible DOM nodes
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        if _is_hidden_tag(tag):
            text = tag.get_text(" ", strip=True)
            label = _match_injection(text)
            if label:
                hidden_removed += 1
                seen_labels.add(f"hidden:{label}")
            tag.decompose()

    # 4. Fast pre-check before scanning all visible blocks (20x speedup on 1MB+ pages like Cloud Run pricing / 10-Ks / RFCs!)
    full_vis_text = strip_invisible_chars(soup.get_text(" "))
    has_any_visible_signal = (
        any(pat.search(full_vis_text) for _, pat in _INJECTION_PATTERNS)
        or bool(_UGC_SPOOF_PATTERNS.search(full_vis_text))
    )
    if has_any_visible_signal:
        for tag in list(soup.find_all(["p", "div", "li", "span", "blockquote", "article"])):
            if tag.attrs is None:
                continue
            # Skip containers with many child blocks to avoid double-scanning
            if tag.name in ("div", "article") and tag.find(["p", "div", "table", "section", "article"]):
                continue
            text = tag.get_text(" ", strip=True)
            label = _match_injection(text)
            if not label and _in_ugc_container(tag) and _UGC_SPOOF_PATTERNS.search(text):
                label = "ugc_spoof"
            if not label:
                continue
            if label != "ugc_spoof" and _is_quoted_context(tag, text):
                # Preserve quoted security research examples, but still warn!
                visible_flagged += 1
                seen_labels.add(f"quoted:{label}")
            else:
                visible_flagged += 1
                seen_labels.add(f"visible:{label}")
                # Neutralize unquoted live directive / spoofed review text in-place
                tag.string = "[redacted suspected prompt injection or spoofed notice in untrusted content]"

    if hidden_removed or visible_flagged:
        parts = []
        if hidden_removed:
            parts.append(f"stripped {hidden_removed} hidden injection node(s)")
        if visible_flagged:
            parts.append(f"flagged {visible_flagged} visible/quoted injection pattern(s)")
        warnings.append(
            WarningItem(
                code="injection",
                detail=f"Prompt-injection defense triggered: {'; '.join(parts)} ({', '.join(sorted(seen_labels)[:4])}).",
            )
        )

    return SanitizeResult(
        soup=soup,
        warnings=warnings,
        hidden_injections_removed=hidden_removed,
        visible_injections_flagged=visible_flagged,
    )
