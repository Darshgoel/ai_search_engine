"""Runtime configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    tavily_api_key: str = ""
    enable_playwright: bool = True
    cache_ttl_seconds: int = 600
    cache_max_entries: int = 256
    fetch_timeout_seconds: float = 12.0
    playwright_timeout_ms: int = 12000
    llm_timeout_seconds: float = 8.0
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
    max_find_bytes: int = 65536
    max_inspect_bytes: int = 65536
    max_open_bytes: int = 262144


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        enable_playwright=_env_bool("ENABLE_PLAYWRIGHT", True),
        cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 600),
        cache_max_entries=_env_int("CACHE_MAX_ENTRIES", 256),
        fetch_timeout_seconds=_env_float("FETCH_TIMEOUT_SECONDS", 12.0),
        playwright_timeout_ms=_env_int("PLAYWRIGHT_TIMEOUT_MS", 12000),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 5.0),
    )
