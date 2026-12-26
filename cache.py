"""In-memory LRU + TTL cache for parsed pages, keyed by normalized URL and auth fingerprint."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from urllib.parse import urldefrag, urlparse, urlunparse

from models import Account, SliceKind, WarningItem


def normalize_url(url: str) -> str:
    clean, _ = urldefrag(url.strip())
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


@dataclass
class ParsedSlice:
    slice_id: str
    kind: SliceKind
    title: str
    content: str
    tokens: int
    date: str | None = None
    warnings: list[WarningItem] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    heading_path: str = ""


@dataclass
class ParsedPage:
    url: str
    final_url: str
    title: str
    date: str | None
    slices: list[ParsedSlice]
    warnings: list[WarningItem]
    status_code: int
    js_rendered: bool = False
    raw_text_tokens: int = 0

    def slice_map(self) -> dict[str, ParsedSlice]:
        return {s.slice_id: s for s in self.slices}


class PageCache:
    """Thread-safe LRU + TTL cache for parsed pages."""

    def __init__(self, ttl_seconds: int = 600, max_entries: int = 256) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str], tuple[float, ParsedPage]] = OrderedDict()

    @staticmethod
    def _key(url: str, account: Account | None) -> tuple[str, str]:
        auth_fp = account.fingerprint() if account and account.has_credentials() else "anon"
        return (normalize_url(url), auth_fp)

    def get(self, url: str, account: Account | None = None) -> ParsedPage | None:
        key = self._key(url, account)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, page = entry
            if now - ts > self._ttl:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return page

    def set(self, url: str, page: ParsedPage, account: Account | None = None) -> None:
        key = self._key(url, account)
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now, page)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
