# AI Search Engine (Search for Agents)

Starter scaffold for **Quackathon × Hack the Flame 2.0 — Search for Agents**.

See [HACKATHON_PLAN.md](HACKATHON_PLAN.md) for the full track overview, six benchmark failure modes, scoring split, and submission checklist.

## Engine HTTP Contract

Local HTTP server bound to `127.0.0.1:8787` by default, exposing three JSON endpoints:

| Endpoint | Role | Purpose |
| --- | --- | --- |
| `GET /health` | Health | Liveness check returning `{"status": "ok"}` |
| `POST /find` | Discover | Find and rank candidate sources |
| `POST /inspect` | Preview | Preview page structure without fetching the full body |
| `POST /open` | Extract | Extract the exact slice needed by the agent |

## Run Locally

```bash
python server.py --port 8787
```

Override host or port with `--host` and `--port`:

```bash
python server.py --host 127.0.0.1 --port 8787
```

## Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Smoke Test with Benchmark Runner

```bash
export ENGINE_CMD="python server.py --port 8787" PORT=8787
QUERY="A query your engine can answer" bash run-benchmark.sh
```

Expected final output: `Engine smoke check passed.`

## Project Layout

- `server.py` — Minimal stdlib HTTP server skeleton for `POST /find`, `POST /inspect`, and `POST /open`.
- `tests/test_server.py` — Stdlib `unittest` suite verifying all three endpoints and error handling.
- `HACKATHON_PLAN.md` — Track rules, benchmark categories, and build checklist.
