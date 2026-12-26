# Quackathon × Hack the Flame 2.0 — Search for Agents

> Source: `tryproduck track.pdf` (7 slides)

## Challenge Overview

**Goal:** Build a search engine for AI agents (*"People browse links. Agents need verified facts."*).

Run a local HTTP server using any stack, model, crawler, or index—no cloud deployment is required.

---

## 1. Engine HTTP Contract (3 Required Endpoints)

All three endpoints must be exposed by your local HTTP server (e.g., `127.0.0.1:8787`):

| # | Endpoint | Role | Responsibility |
|---|----------|------|----------------|
| 1 | `POST /find` | **Discover** | Find and rank the best candidate sources. |
| 2 | `POST /inspect` | **Preview** | Preview page structure without fetching everything. |
| 3 | `POST /open` | **Extract** | Pull the exact slice the agent needs. |

---

## 2. Benchmark Coverage (Six Failure Modes to Handle)

Your engine will be tested on messy web scenarios across six categories:

1. **Discovery & ranking** — Find the right source, not SEO noise.
2. **JS rendering & access** — Handle dynamic pages and role-gated search.
3. **Freshness & version drift** — Prefer current facts over stale versions.
4. **Prompt injection & safety** — Ignore instructions embedded in pages.
5. **Precise extraction** — Pull exact facts, not entire pages.
6. **Multi-hop synthesis** — Combine evidence across pages accurately.

---

## 3. Scoring & Evaluation Rules

- **Total tasks:** 27 live tasks.
- **Grading criteria:** Exact facts, supporting evidence, and citations.
- **Task split:**
  - **08 Practice Tasks:** Scores are public on the leaderboard.
  - **19 Final Tasks:** Includes the hard `H-*` track; scores remain hidden until the reveal.
- **Anti-memorization:** Fresh sites and fresh values are generated every run, so memorized answers will not work.

---

## 4. Local Runner & Submission Workflow

**Prerequisites (from Benchmark Guide quickstart):**
- Bash
- Node.js 22 or newer
- Standalone runner script (`run-benchmark.sh`) — no benchmark repo clone required.

### Execution Modes

1. **Local Smoke Check (`MODE=check`)** — Validate all three endpoints locally:
   ```bash
   export ENGINE_CMD="python3 server.py --port 8787" PORT=8787
   QUERY="A query your engine can answer" bash run-benchmark.sh
   ```
   - Expected last line: `Engine smoke check passed.`

2. **Practice Run (`MODE=practice`)** — Run against the 8 public practice tasks using your team pass and participant name, then check the public leaderboard.

3. **Official Final Submission (`MODE=final`)** — **Locks in one official submission.** Only run once practice results and all 6 benchmark failure modes are verified.

---

## 5. Logistics & Links

- **Account & Team Pass:** `hack.produck.dev`
- **Community:** Join Discord or WhatsApp from the event page.
- **Deadline & Reveal:** TBA (IST).

---

## 6. Build & Submission Checklist

- [ ] Create account and retrieve team pass at `hack.produck.dev`
- [ ] Join community channel (Discord / WhatsApp) and note official deadline (IST)
- [ ] Download standalone runner (`run-benchmark.sh`) and verify Bash + Node.js 22+
- [ ] Implement local HTTP server with:
  - [ ] `POST /find` (source discovery & ranking, resistant to SEO noise)
  - [ ] `POST /inspect` (lightweight page structure preview)
  - [ ] `POST /open` (targeted slice extraction)
- [ ] Add defenses and capabilities for all 6 benchmark areas:
  - [ ] Discovery & ranking (filter SEO noise)
  - [ ] JS rendering & role-gated access
  - [ ] Freshness & version-drift preference
  - [ ] Prompt injection & safety filtering
  - [ ] Precise fact extraction with evidence & citations
  - [ ] Multi-hop cross-page synthesis
- [ ] Pass local validation (`MODE=check` → `Engine smoke check passed.`)
- [ ] Run practice evaluation (`MODE=practice`) and inspect public leaderboard scores
- [ ] Iterate until practice scores and `H-*` edge cases are solid
- [ ] Submit final locked run (`MODE=final`) before deadline
