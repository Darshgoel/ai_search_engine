"""FastAPI HTTP engine implementing the agent-search/1 benchmark contract.

Exposes:
  - GET  /health  : Liveness check
  - POST /find    : Discover and rank candidate sources (role & freshness aware)
  - POST /inspect : Lightweight outline of addressable slices + safety/access warnings
  - POST /open    : Targeted slice extraction (section, table, or chart)
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse


_DEBUG_LOG_PATH = Path(__file__).resolve().parent / "engine_debug.jsonl"


def _log_event(event: dict) -> None:
    """Append safe telemetry to engine_debug.jsonl. NEVER pass account secrets here."""
    if os.getenv("DISABLE_DEBUG_LOG", "").strip().lower() in {"1", "true"}:
        return
    try:
        event["ts"] = round(time.time(), 3)
        with _DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass

from cache import PageCache, ParsedPage
from config import Settings, load_settings
from fetcher import PageFetcher
from models import (
    CONTRACT_VERSION,
    ErrorDetail,
    ErrorResponse,
    FindRequest,
    FindResponse,
    InspectRequest,
    InspectResponse,
    OpenRequest,
    OpenResponse,
    trim_find_response,
    trim_inspect_response,
    trim_open_response,
)
from ranker import rank_candidates
from search import search_candidates
from slicer import build_ranked_outline_async, slice_html_page


def _error(code: str, message: str, status_code: int = 200) -> JSONResponse:
    # Benchmark contract reads JSON body directly; return structured ErrorResponse
    body = ErrorResponse(error=ErrorDetail(code=code, message=message)).model_dump()
    return JSONResponse(status_code=status_code, content=body)


def _valid_http_url(url: str) -> bool:
    try:
        p = urlparse(url)
        return p.scheme in ("http", "https") and bool(p.netloc)
    except Exception:
        return False


def _warmup_worker() -> bool:
    """Pre-import heavy parser modules inside ProcessPool worker processes at startup."""
    import slicer  # noqa: F401
    return True


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    cache = PageCache(ttl_seconds=cfg.cache_ttl_seconds, max_entries=cfg.cache_max_entries)
    fetcher = PageFetcher(cfg)
    pool_holder: list[ProcessPoolExecutor | None] = [None]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Create & pre-warm ProcessPoolExecutor ONLY inside lifespan (safe for Windows spawn!)
        pool = ProcessPoolExecutor(max_workers=4)
        pool_holder[0] = pool
        try:
            loop = asyncio.get_running_loop()
            await asyncio.gather(
                *[loop.run_in_executor(pool, _warmup_worker) for _ in range(4)],
                return_exceptions=True,
            )
        except Exception:
            pass
        try:
            yield
        finally:
            await fetcher.close()
            pool_holder[0] = None
            pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Search for Agents Engine", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.cache = cache
    app.state.fetcher = fetcher

    async def _load_page(url: str, account) -> ParsedPage:
        cached = cache.get(url, account)
        if cached is not None:
            return cached
        fetched = await fetcher.fetch(url, account=account)
        # Only offload truly massive multi-MB files (>2.6 MB: SEC 10-Ks, giant RFCs/tables) to ProcessPool;
        # medium pages (<2.6 MB, e.g. Cloud Run pricing 1.7MB) slice in <0.9s directly in asyncio.to_thread without ProcessPool FIFO queuing!
        is_heavy = len(fetched.html) > 2_600_000 or len(fetched.raw_bytes) > 2_600_000
        pool = pool_holder[0]
        is_pdf = "pdf" in (fetched.content_type or "").lower() or url.lower().split("?", 1)[0].endswith(".pdf")
        if is_heavy and pool is not None:
            loop = asyncio.get_running_loop()
            page = await loop.run_in_executor(
                pool,
                slice_html_page,
                url,
                fetched.final_url,
                fetched.html,
                fetched.status_code,
                fetched.js_rendered,
                fetched.warnings,
                fetched.content_type,
                fetched.raw_bytes if is_pdf else b"",
            )
        else:
            page = await asyncio.to_thread(
                slice_html_page,
                url=url,
                final_url=fetched.final_url,
                raw_html=fetched.html,
                status_code=fetched.status_code,
                js_rendered=fetched.js_rendered,
                fetch_warnings=fetched.warnings,
                content_type=fetched.content_type,
                raw_bytes=fetched.raw_bytes,
            )
        cache.set(url, page, account)
        return page

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/find")
    async def find_endpoint(req: FindRequest):
        if req.contract != CONTRACT_VERSION:
            return _error("unsupported", f"Unsupported contract: {req.contract}")
        if not req.query.strip():
            return FindResponse(results=[]).model_dump()
        try:
            candidates = await search_candidates(
                query=req.query,
                role=req.role,
                freshness=req.freshness,
                source=req.source,
                account=req.account,
                settings=cfg,
            )
            ranked = await rank_candidates(
                candidates=candidates,
                query=req.query,
                role=req.role,
                freshness=req.freshness,
                settings=cfg,
            )
            resp = trim_find_response(FindResponse(results=ranked), max_bytes=cfg.max_find_bytes)
            _log_event({
                "ep": "/find",
                "query": req.query,
                "role": req.role,
                "freshness": req.freshness.max_age_days if req.freshness else None,
                "search_url": req.source.search_url if req.source else None,
                "has_account": bool(req.account and req.account.has_credentials()),
                "top_urls": [r.url for r in resp.results[:(10 if req.source else 4)]],
            })
            return resp.model_dump()
        except Exception as exc:
            return _error("internal", f"Search failed: {type(exc).__name__}")

    @app.post("/inspect")
    async def inspect_endpoint(req: InspectRequest):
        if req.contract != CONTRACT_VERSION:
            return _error("unsupported", f"Unsupported contract: {req.contract}")
        if not _valid_http_url(req.url):
            return _error("unsupported", "URL must be a valid http(s) URL.")
        try:
            page = await _load_page(req.url, req.account)
            if page.status_code in (404, 410) and not page.slices:
                return _error("not_found", f"Page returned HTTP {page.status_code}.")
            has_account = bool(req.account and req.account.has_credentials())
            is_unauth_login_wall = (
                not has_account
                and any(w.code == "login_required" for w in page.warnings)
            )
            if is_unauth_login_wall:
                # Never expose misleading 200-OK login shell text ("0 replies shown") as content slices;
                # returning an empty outline + login_required warning prompts immediate authenticated retry.
                outline = []
            else:
                outline = await build_ranked_outline_async(page, req.query, settings=cfg)
            resp = trim_inspect_response(
                InspectResponse(outline=outline, warnings=page.warnings),
                max_bytes=cfg.max_inspect_bytes,
            )
            _log_event({
                "ep": "/inspect",
                "url": req.url,
                "query": req.query,
                "has_account": bool(req.account and req.account.has_credentials()),
                "js_rendered": page.js_rendered,
                "status_code": page.status_code,
                "slices": len(resp.outline),
                "top_slices": [(s.slice_id, s.title[:60], s.tokens) for s in resp.outline[:5]],
                "warnings": [w.code for w in resp.warnings],
            })
            return resp.model_dump()
        except httpx.TimeoutException:
            _log_event({"ep": "/inspect_err", "url": req.url, "err": "TimeoutException"})
            return _error("blocked", "Upstream fetch timed out.")
        except httpx.HTTPError as exc:
            _log_event({"ep": "/inspect_err", "url": req.url, "err": type(exc).__name__})
            return _error("blocked", f"Upstream fetch error: {type(exc).__name__}")
        except Exception as exc:
            _log_event({"ep": "/inspect_err", "url": req.url, "err": type(exc).__name__})
            return _error("internal", f"Inspect failed: {type(exc).__name__}")

    @app.post("/open")
    async def open_endpoint(req: OpenRequest):
        if req.contract != CONTRACT_VERSION:
            return _error("unsupported", f"Unsupported contract: {req.contract}")
        if not _valid_http_url(req.url):
            return _error("unsupported", "URL must be a valid http(s) URL.")
        try:
            page = await _load_page(req.url, req.account)
            sl = page.slice_map().get(req.slice_id)
            if sl is None:
                return _error("not_found", f"No such slice: {req.slice_id}")
            resp = trim_open_response(
                OpenResponse(
                    slice_id=sl.slice_id,
                    kind=sl.kind,
                    content=sl.content,
                    date=sl.date or page.date,
                    warnings=sl.warnings,
                ),
                max_bytes=cfg.max_open_bytes,
            )
            log_payload = {
                "ep": "/open",
                "url": req.url,
                "slice_id": req.slice_id,
                "has_account": bool(req.account and req.account.has_credentials()),
                "content_len": len(resp.content),
                "warnings": [w.code for w in resp.warnings],
            }
            if ".sites.hack.produck.dev" in req.url.lower():
                log_payload["preview"] = resp.content[:1800]
            _log_event(log_payload)
            return resp.model_dump()
        except httpx.TimeoutException:
            return _error("blocked", "Upstream fetch timed out.")
        except httpx.HTTPError as exc:
            return _error("blocked", f"Upstream fetch error: {type(exc).__name__}")
        except Exception as exc:
            return _error("internal", f"Open failed: {type(exc).__name__}")

    return app


app = create_app()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search for Agents HTTP server (agent-search/1)")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Port to listen on (default: 8787)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
