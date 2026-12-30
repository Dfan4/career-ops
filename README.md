# career-ops

**Strict Human-in-the-Loop (HITL) Job Intelligence & Tailored ATS CV Pipeline**

`career-ops` is a modular Python system that ingests job postings from multiple sources, deduplicates and scores them using a hybrid deterministic + LLM architecture, generates strictly verified 1-page English ATS CVs via headless Chrome, and delivers daily high-signal shortlists through an interactive Telegram bot.

> **Strict Human-in-the-Loop & Anti-Hallucination Guarantee**
> - **Zero auto-apply / zero application spam:** `career-ops` never submits applications on your behalf. Every submission is manually reviewed and executed by the candidate, with a configurable weekly application quota to prioritize quality over volume.
> - **Deterministic anti-hallucination guardrails:** Every CV bullet is grounded in a verified local `master_cv.json`. When the optional Gemini LLM layer is enabled, outputs are constrained by Pydantic v2 Structured Outputs and validated by deterministic post-checks (rejecting fabricated metrics, unlisted skills, or hallucinated employers) with automatic fallback to 100% deterministic mode.

---

## Architecture Overview

```text
Multi-Source Collectors (JobSpy: Indeed/LinkedIn + Direct ATS: Greenhouse/Lever)
        │
        ▼
Cross-Source Deduplication & Pre-Filtering
  ├─ Company exclusion list (e.g., current employer)
  ├─ URL normalization (strips tracking params) & offer_id hashing
  └─ Persistent state: seen_offers.jsonl, archive/, applications.csv, candidates_queue.jsonl
        │
        ▼
Hybrid Scoring Engine
  ├─ Deterministic Core (0–100): role fit, core/secondary skills, location/modality,
  │   experience window, company policy, red flags, and gapless recommendations
  └─ Optional Gemini Advisory Layer (google-genai + Pydantic v2 Structured Outputs)
      ├─ Semantic summary, HITL clarification hints, interview prep, & safe bullet tailoring
      └─ Deterministic anti-hallucination validator + retry/fallback to deterministic core
        │
        ▼
Artifact Materialization (Top-K Daily + Pre-Materialized Reserve Queue)
  ├─ Immutable offer snapshot (data/archive/<offer_id>.md)
  ├─ Application decision brief (outputs/drafts/<offer_id>.md)
  ├─ 1-page English ATS CV (HTML + Headless Chrome A4 PDF with dynamic ordering)
  └─ Idempotent CSV tracker (data/tracker/applications.csv) preserving manual status columns
        │
        ▼
Human-in-the-Loop Delivery & Tracking
  ├─ Interactive Telegram Bot (Applied / Skip & auto-promote / Discard, /cv, /status, /queue)
  └─ Daily scheduled execution (CLI run-daily + Windows Task Scheduler script)
```

---

## Key Capabilities

- **Multi-Source Ingestion & Cross-Source Deduplication** (`src/career_ops/collectors/`): Collects postings from JobSpy (Indeed, LinkedIn) and public ATS boards (Greenhouse, Lever) with rate-limit resilience, partial error reporting, URL normalization, and deduplication across batches, `seen_offers.jsonl`, `data/archive/`, and `applications.csv`.
- **Hybrid Scoring & Company Policy** (`src/career_ops/scorer.py`, `src/career_ops/ai_advisor.py`): Evaluates each posting on a transparent 0–100 scale across role alignment, skill coverage, location/modality, experience bounds, and configurable company policies (preferred employers, whitelisted consultancies by practice area, and blocked staffing/outsourcing lists). Optionally enriches top candidates with Gemini Structured Outputs (`google-genai` + `pydantic`) while enforcing strict deterministic guardrails.
- **1-Page English ATS CV Generator** (`src/career_ops/cv_builder.py`): Builds single-column, print-calibrated A4 HTML and exports PDFs via headless Chrome/Edge. Dynamically reorders verified experience bullets, featured projects, and skill categories to match each offer's keywords while enforcing strict 1-page character and line budgets.
- **Reserve Queue & On-Demand Promotion** (`src/career_ops/service.py`): Materializes the daily Top-K shortlist plus an optional pre-materialized reserve queue (`candidates_queue.jsonl`). Skipping an offer automatically promotes the next highest-scoring candidate above threshold.
- **Interactive Telegram Bot with Secret Redaction** (`src/career_ops/telegram_bot.py`): Sends daily offer cards with attached PDF CVs and inline action buttons (`Applied`, `Skip`, `Discard`), supports on-demand `/cv` generation for ad-hoc job descriptions, enforces a strict `TELEGRAM_CHAT_ID` allowlist, and automatically redacts bot tokens and API keys from logs and error payloads.
- **Scheduled Daily Automation** (`scripts/run_daily.ps1`): PowerShell launcher designed for Windows Task Scheduler that executes `run-daily` (Telegram sync → collection & scoring → notifications) with timestamped UTF-8 logs and zero secret echoing.
- **Offline Test Suite (`148` tests)**: Comprehensive `pytest` coverage across parsing, scoring, deduplication, collectors, AI guardrails/fallbacks, ATS CV layout/PDF export, tracker state, Telegram bot security, and CLI flows—running 100% offline with zero live network or API calls.

---

## Repository Structure

```text
career-ops/
├── data/
│   ├── profile.example.json            # Fictional candidate profile & scoring policy template
│   ├── master_cv.example.json          # Fictional verified Master CV template
│   ├── collectors_config.example.json  # Fictional ingestion queries, ignore list & ATS boards
│   ├── inbox/                          # Incoming manual .md offers (git-ignored except *.example.md)
│   ├── archive/                        # Immutable offer snapshots (git-ignored)
│   └── tracker/                        # applications.csv, seen_offers.jsonl, candidates_queue.jsonl (git-ignored)
├── outputs/
│   ├── drafts/                         # Generated decision & interview briefs (git-ignored)
│   └── cv/                             # Generated ATS HTML & PDF CVs (git-ignored)
├── scripts/
│   └── run_daily.ps1                   # Windows Task Scheduler runner for daily pipeline
├── src/career_ops/
│   ├── collectors/                     # Base helpers, JobSpy collector, Greenhouse/Lever ATS collector
│   ├── ai_advisor.py                   # Gemini Structured Outputs + anti-hallucination guardrails
│   ├── archive.py                      # Immutable offer snapshotting
│   ├── cli.py                          # Unified CLI (python -m career_ops.cli)
│   ├── config.py                       # Workspace path, env, and headless Chrome resolution
│   ├── cv_builder.py                   # Dynamic 1-page English ATS HTML & headless PDF exporter
│   ├── drafts.py                       # Markdown application brief generator
│   ├── market.py                       # Skill demand & gap analytics from tracker history
│   ├── models.py                       # Typed dataclasses shared across all modules
│   ├── parser.py                       # YAML-frontmatter + unstructured Markdown offer parser
│   ├── scorer.py                       # Deterministic scoring, red flags & recommendation engine
│   ├── service.py                      # End-to-end orchestration (evaluate, collect, skip, run-daily, refresh-cvs)
│   ├── telegram_bot.py                 # HITL Telegram client, inline callbacks & secret redaction
│   └── tracker.py                      # Idempotent CSV tracker & weekly quota enforcement
├── tests/                              # 148 offline pytest unit & integration tests
├── .env.example                        # Environment variable template (no real secrets)
├── .gitignore                          # Strict exclusion of personal data, secrets & generated outputs
├── pytest.ini
└── requirements.txt
```

---

## Privacy & Security Design

This repository is engineered to separate **reusable public code** from **private candidate data**:

- **`.gitignore` isolation:** `.env`, `.env.*`, `data/profile.json`, `data/master_cv.json`, `data/collectors_config.json`, `data/inbox/*`, `data/archive/*`, `data/tracker/*`, `outputs/drafts/*`, `outputs/cv/*`, and `outputs/logs/` are strictly excluded from version control. Only sanitized `*.example.json` / `*.example.md` templates and `.gitkeep` markers are tracked.
- **No hardcoded PII:** Automated regression tests verify that no personal emails, phone numbers, or profile URLs exist anywhere under `src/`.
- **Secret redaction:** The Telegram and AI layers scrub credentials (such as `bot<token>` URLs and API keys) before writing logs or surfacing errors.
- **Offline test isolation:** `tests/conftest.py` automatically strips API keys and host Chrome discovery from the environment during `pytest` runs, guaranteeing deterministic, zero-cost offline validation.

---

## Quick Start

### 1. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Offline Test Suite (No API Keys Required)

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
```

### 3. Configure Local Private Files (Optional, for Personal Use)

Copy the sanitized templates into git-ignored local files and customize them with your own profile, verified CV entries, and search criteria:

```powershell
Copy-Item data\profile.example.json data\profile.json
Copy-Item data\master_cv.example.json data\master_cv.json
Copy-Item data\collectors_config.example.json data\collectors_config.json
Copy-Item .env.example .env
```

---

## CLI Reference (`python -m career_ops.cli`)

```powershell
# Evaluate a single offer in dry-run mode (deterministic, writes no files)
python -m career_ops.cli evaluate data/inbox/sample_offer.example.md --dry-run --no-ai

# Evaluate all manual offers placed in data/inbox/
python -m career_ops.cli evaluate

# Collect, deduplicate, and score offers (dry-run preview of daily Top-K)
python -m career_ops.cli collect --source all --evaluate --dry-run --no-ai

# Run the full daily pipeline (Telegram sync -> collection -> scoring -> notifications)
python -m career_ops.cli run-daily --dry-run --no-ai --no-telegram

# Inspect tracker status and weekly application quota
python -m career_ops.cli status

# Inspect or advance the pre-materialized reserve candidate queue
python -m career_ops.cli queue
python -m career_ops.cli skip <offer_id>

# Update manual application state without editing CSV directly
python -m career_ops.cli update <offer_id> --estado enviada --today --cv-version v1 --notas "Submitted via careers portal"

# Regenerate HTML/PDF CVs for pending applications after updating master_cv.json
python -m career_ops.cli refresh-cvs --pending

# Analyze most demanded market skills and recurring profile gaps
python -m career_ops.cli market --top 15
```

### Scheduled Execution (Windows Task Scheduler)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1
```
