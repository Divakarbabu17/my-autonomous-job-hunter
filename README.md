# Autonomous Job Hunter

Autonomous Job Hunter is a locally controlled Windows application for discovering jobs,
matching them against a verified resume, preparing application drafts, and requiring
approval before submission by default.

## Quick start with Docker (Windows, Docker Desktop)

Prerequisites: Docker Desktop running, and Ollama running natively on Windows with the
model pulled (`ollama pull qwen3:4b`). No Python virtual environment is needed.

```powershell
cd C:\Users\mrdee\myappserch
Copy-Item .env.example .env      # optional; the containers have working defaults
docker compose up -d --build     # start (and rebuild after code changes)
```

| What | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| Swagger / API docs | http://localhost:8000/docs |

| Task | PowerShell command |
|---|---|
| Start | `docker compose up -d --build` |
| Check containers | `docker compose ps` (both should show `healthy`) |
| View logs | `docker compose logs -f` (one service: `docker compose logs -f api`) |
| Stop | `docker compose down` (data is kept) |
| Rebuild | `docker compose up -d --build` |
| Restart | `docker compose restart` |
| Check Ollama from the API container | `Invoke-RestMethod http://localhost:8000/api/llm/status` |

### Using the app (dashboard at http://localhost:8501)

1. **Profile tab: upload your resume** (.md, .txt, .pdf or .docx; add several to combine them),
   then press **Read resume(s)**. Skills, years of experience, location and relocation are read
   from the resume itself. Nothing is invented.
2. **Check and save your search:** countries/regions to search, where you live, whether you need
   visa sponsorship, whether you'll relocate, and the job titles to look for (suggested from your
   resume; add your own). **Save** re-scores every stored job immediately.
3. **Overview tab: press Start Agent.** Discovery runs straight away and then every
   `DISCOVERY_INTERVAL_MINUTES` while the agent runs. **Discover now** queues an extra cycle.
4. **Jobs tab:** filter by country, title, score, recommendation and sponsorship. Pick a job to see
   the score breakdown, your matching and missing skills, seniority/experience/location fit, the
   sponsorship evidence sentence with its source link, and the explanation. **Apply with the agent**
   starts an application; **Send to my review queue** is for jobs you'll apply to entirely yourself.
5. **Profile tab, sections 4–5 (before the agent applies anywhere):** confirm your **contact details**
   (nothing is typed into any form until you do), upload your resume as **PDF or DOCX** (employers'
   forms don't accept Markdown), and optionally switch on **automatic applications** so the agent
   prepares applications for your best "Apply" matches by itself.
6. **My applications tab:** see *Applications: how it works* below.
7. **Review queue tab:** the manual route: **Approve**, apply through the link, press **I've applied**.
8. **Discovery history tab:** every cycle and board, with new, updated, unchanged, duplicate and
   relevant counts, errors, and the last successful discovery time.

**How jobs are found:** public job-board APIs of the companies in `DEFAULT_BOARDS`
(`app/services/discovery.py`: 24 Greenhouse, Lever and Ashby boards that hire for AI infrastructure,
distributed systems and backend roles). To change the list, create `data/job_boards.json` with
entries like `{"source": "greenhouse", "slug": "elastic", "company": "Elastic"}`. Under Docker,
copy it into the volume: `docker compose cp job_boards.json api:/app/data/job_boards.json`.
Only engineering roles in your selected countries (or remote roles in a selected region) are stored.

**How jobs are scored (fixed rules, 0–100; the AI never sets the score):** title fit 30, skill
coverage 35, seniority 15, experience 10, location 10. If you need sponsorship for the job's
country: confirmed 0, possible −3, not mentioned −6, and "no sponsorship" caps the score at 40 and
marks the job **Skip**. A job outside your countries is also **Skip**. Apply ≥ `MIN_MATCH_SCORE`
(70), Review ≥ 50. Qwen3 adds a short written explanation for top jobs, limited to skills the
facts contain, through a one-at-a-time AI queue (`OLLAMA_MAX_CONCURRENCY`).

### Applications: how it works

For each application the agent opens the employer's application page in a headless browser
(Playwright/Chromium), reads the form, and then either submits it, waits for your approval, or
hands it to you with the reason. It never solves CAPTCHAs, signs in, invents answers, or ignores
robots.txt.

| Step | What happens |
|---|---|
| Policy | robots.txt must allow the page (and any iframe holding the form). Pressing Submit also needs the site in `ALLOWED_APPLICATION_DOMAINS` (empty by default = never auto-submit). At most `MAX_APPLICATIONS_PER_DAY` automated submissions per 24 h. |
| Read the form | Fields, labels, required flags and options from every frame; an "Apply" link is followed once. A CAPTCHA, sign-in, verification code or assessment stops here. |
| Answers | Name, email, phone, links and city from your **confirmed** contact details; the uploaded PDF/DOCX resume with the most skill overlap; a cover letter (built only from profile facts) only if the form requires one; answers you gave before and chose to reuse. Optional questions it can't answer truthfully are left blank; demographic questions are left blank (or "decline" when required). Legal declarations, work authorisation and sponsorship questions are asked **for every application**, never reused. |
| Submit | `approval_required`: status **Ready to Submit** until you press **Approve and submit**. `controlled_automatic`: submits straight away where permitted. "Submit clicked" is saved *before* the click; a crash after it is never retried. |
| Verify | **Applied** only when the page shows a confirmation; the reference number and a screenshot are kept. Otherwise **Needs your action: check if it was received**. |

**Needs your action** shows the reason (CAPTCHA, sign-in, declaration, questions, missing
information, site not allowed, unverified submission). You can answer the questions (and tick
"reuse"), press **I submitted this application** after doing it yourself on the employer's site
(optionally with the confirmation number), retry, or cancel.

**Permanent record:** each application keeps an immutable snapshot of the full job description
taken when it was prepared (postings change or disappear), the exact resume and cover-letter bytes
(downloadable), every question and answer with where the answer came from, the confirmation, and a
timestamped execution history. Mark **Interview invitation** or **Rejected** later; the **Interview
prep pack** bundles the job description, the submitted resume text, the cover letter and your answers.

**Reality check on today's boards:** Lever forms use hCaptcha, many Greenhouse jobs redirect to the
employer's site with the form in an iframe that boards.greenhouse.io's robots.txt disallows, and
most forms ask required custom or legal questions. Expect many applications to need your action;
the prepared answers make finishing them quick.

### Service architecture

```text
 Windows host                                  Docker Desktop (compose project "job-hunter")
 ─────────────                                 ────────────────────────────────────────────
 Browser ── localhost:8501 ──────────────────► dashboard  (Streamlit)
        └── localhost:8000 ───────────────┐        │  http://api:8000  (compose network)
                                          └──────► api        (FastAPI + agent scheduler)
 Ollama + qwen3:4b (native, CPU) ◄── host.docker.internal:11434 ──┘
                                               both ──► volume "job_hunter_data" (/app/data)
                                                         ├─ database/job_hunter.db (SQLite)
                                                         └─ logs/job_hunter.log
```

- **One image, two services.** `api` runs `python run.py api`; `dashboard` runs Streamlit.
  The dashboard calls the API by its service name (`API_BASE_URL=http://api:8000`), never `localhost`.
- **SQLite stays SQLite.** There is no separate database container: the app uses a SQLite
  file, which both services share through the named volume `job_hunter_data`. A database
  server would add a new technology without benefit at this scale.
- **Ollama stays on Windows.** Model weights are not copied into any image. The API reaches
  Ollama at `DOCKER_OLLAMA_BASE_URL` (default `http://host.docker.internal:11434`). If Ollama
  isn't up yet, the API still starts and reports healthy, logs a warning, returns `503` from the LLM
  endpoints, and retries connection failures before giving up.
- **Ports are bound to 127.0.0.1**, so the API (which has no authentication) is not exposed to
  your local network.
- **Restart policy** `unless-stopped`: containers come back after a crash or a Docker Desktop
  restart, but stay down after `docker compose down`.
- **Health checks:** the API checks `/api/status` (independent of Ollama) and the dashboard checks
  Streamlit's `/_stcore/health`. The dashboard waits for a healthy API before it starts.
- **Logs** go to stdout (`docker compose logs`, rotated at 3 × 10 MB) and to
  `/app/data/logs/job_hunter.log` in the volume.

### Data and configuration

- **First start:** if the volume is empty, the API copies your existing
  `data\database\job_hunter.db` into it once (SQLite backup API, read-only mount). After that,
  the volume is the source of truth and is never overwritten. To start with an empty database
  instead, set `SEED_DATABASE=false` in `.env` before the first `up`.
- **Persistence:** data survives `restart`, `down`/`up` and rebuilds. Only
  `docker compose down -v` deletes the volume, and with it all container data.
- **Backup the volume's database to Windows:**
  `docker compose cp api:/app/data/database/job_hunter.db .\job_hunter_backup.db`
- **Configuration:** `.env` is read at runtime through `env_file` and is excluded from the image
  (`.dockerignore`). Put any future secrets there. Compose overrides `HOST`, `DATA_DIR`,
  `DATABASE_URL`, `OLLAMA_BASE_URL` and `API_BASE_URL` inside the containers, so the same `.env`
  still works for native runs.
- `resumes\`, `data\`, `tests\` and `.venv\` are never copied into the image.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `failed to connect to the docker API ... dockerDesktopLinuxEngine` | Start Docker Desktop and wait until it says "Engine running". |
| `/api/llm/status` shows `"available": false` | Start Ollama on Windows (`ollama serve` or the tray app). If it still fails, set the Windows environment variable `OLLAMA_HOST=0.0.0.0` and restart Ollama. |
| `/api/llm/generate` returns `504` after 180 s | The thinking model `qwen3:4b` ran out of time or tokens before answering (this also happens natively). Use a more specific prompt, or raise `OLLAMA_REQUEST_TIMEOUT_SECONDS` / `OLLAMA_MAX_TOKENS` in `.env`. |
| Port 8000 or 8501 already in use | Stop the native `python run.py api/dashboard` processes first. |

## Target role context (context-aware matching)

Profile → **Target role context**: describe the job you want in your own words: role, domain,
level, architecture focus, and what to avoid. For example: *"Staff-level AI infrastructure role:
distributed inference architecture at scale, high availability, technical leadership. Not
interested in frontend."*

Every job is then also scored on what the work actually is, compared with this text and your resume
(`app/services/context_matching.py`, rule-based; the AI never sets scores):

| Part | Weight | What it compares |
|---|---|---|
| domain | 30 | the job's main domain(s) (title + what dominates the description) vs. your target |
| responsibilities | 30 | each listed responsibility vs. evidence in your resume and context |
| scope | 25 | architecture/system scope (scale, availability, ownership, technical leadership...) vs. your focus |
| seniority | 15 | level from the title *and* the description (scope, years) vs. the level you target |

Final score = 55% keyword/fact score + 45% context fit. With no context, scores are exactly as
before. Hard rules still apply (no sponsorship where you need it, or a location outside your
countries, means Skip). The Jobs tab shows the context fit, its reasons and concerns, and the
responsibilities your resume doesn't show yet. Matching doesn't depend on any account connection.

## Account connections (Naukri, LinkedIn)

The **Account connections** tab has one card per platform. Each shows its status (Connected /
Disconnected / Login Required), last successful login, last sync, and Connect / Reconnect /
Disconnect.

- **Connect** opens a Chromium window **on your Windows desktop** (from the API container,
  through WSLg's display). You type your password and OTP yourself. The agent never reads or stores
  them; it only watches for the moment you're logged in.
- **Sessions:** each platform has its own browser, lock and encrypted session file
  (`/app/data/connections/<platform>/session.enc`, Fernet). Only the platform's own cookies are
  kept, and sessions survive restarts. The key is `SESSION_ENCRYPTION_KEY` in `.env`, or one is
  generated once into `/app/data/secrets/session.key`. Cookie values are never logged.
- **Status** comes from the saved session's expiry; an expired one shows **Login Required**.
- **Nothing waits for these:** logins run in their own background threads, and discovery and
  matching never use them.

**Naukri: forced resume refresh.** Right after every successful Connect/Reconnect login, the
agent opens your Naukri profile and uploads your **primary resume** (Profile → "Primary resume";
default: the latest PDF/DOCX). It does this every time, even if the file is identical to last time:
no hash, date or version check can skip it. It counts as success only when Naukri visibly confirms
the upload. Every attempt is recorded (status, resume file + sha256, time) and the latest one is
shown on the card. Only one refresh can run per login session (an in-process lock plus a database
index). A CAPTCHA, OTP, confirmation prompt or upload error pauses immediately: nothing is
confirmed for you, the window stays open for you, a banner tells you, and **Retry resume
refresh** runs it again. The first real Naukri login is the first time the agent sees Naukri's live
page; if it can't recognise the confirmation, the attempt is recorded as a failure, never as
success.

**LinkedIn: status only.** LinkedIn prohibits automated access without its permission, so the
agent opens the login page, records the login you do, and closes the window. It does no job
discovery, no messaging, and no requests of its own.

**Not on Windows 11 / no WSLg?** The window needs a display. Without
`/run/desktop/mnt/host/wslg`, run the API natively (`python run.py api`) to log in.

## Architecture

- `app/api`: FastAPI control/status API.
- `app/dashboard`: Streamlit interface for status and job/application review.
- `app/database`: SQLAlchemy/SQLite models and repository operations.
- `app/agents`: Specialized discovery, matching, resume, application, and tracking agents.
- `app/orchestrator`: Future LangGraph workflows and shared state.
- `app/services`: Replaceable LLM, browser, and job-source adapters.
- `app/scheduler`: APScheduler discovery and recovery jobs.
- `app/core`: Configuration, logging, lifecycle, and shutdown infrastructure.

The dashboard and API communicate through the local HTTP API and both persist state in
SQLite. Future agents will be routed through durable pending tasks so they can resume
after a restart. LLM access is isolated behind a service interface, with Ollama as the
CPU-first provider.

## Phase 1 scope

Phase 1 provides the project skeleton, environment configuration, SQLite persistence,
FastAPI status endpoints, lifecycle controls, and a Streamlit dashboard shell. The final
gap review added evidence-backed visa classification, modular Ashby/Greenhouse/Lever
discovery, durable resume profiles/version history, application duplicate and approval
guards, and restart-safe task/runtime controls. Actual application form filling and
submission remain disabled.

## OpenApply review and integration

OpenApply (MIT licensed) was reviewed for reusable architecture and implementation patterns.
The repository is Node-first, while this application remains Python-first. We ported only
the concepts that provide a clear benefit:

- Greenhouse and Lever public JSON source adapters.
- Retry, timeout and normalized-job patterns.
- HTML-to-text, remote-work and salary parsing.
- Deterministic 0–100 job matching.
- Resume truth checks that block invented names, employers, titles and employment dates.
- Normalized company/title duplicate detection.

No Node runtime or MCP integration was added. Browser application filling and submission
remain disabled until a later Playwright/Python implementation and explicit approval workflow.
OpenApply's implementation concepts and copyright notice are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Phase 1 completion and gap review

- Visa sponsorship is represented as `confirmed`, `possible`, `unknown`, or `unavailable`;
  detected evidence is saved with the employer application URL.
- Greenhouse, Lever, and Ashby are independent adapters in `app/services/job_sources.py`.
- The original master resume is registered as immutable; the AI Infrastructure,
  Distributed Systems, and Senior Backend profiles and generated versions reference it,
  preserve content hashes, and pass the factuality guard before being saved.
- Duplicate company/title applications are blocked by the repository. An application can
  only enter `Applied` after a user-approval record; status changes are retained as events.
- Pending work is stored in SQLite. On restart, interrupted tasks return to pending.
  Start is idempotent and Stop waits for in-flight work before shutting down its scheduler.
- Phase 1 submission remains approval-required; there is no automated browser submitter.

## Phase 2: Ollama and Qwen3

The Ollama adapter is in `app/services/llm_service.py`. It uses Ollama's local HTTP API,
reports if the selected model is installed, requests CPU-only inference (`num_gpu=0`),
uses a deterministic temperature/seed by default, and supports schema-constrained JSON
responses. The default starting model is `qwen3:4b`; it is intentionally smaller than
the largest Qwen3 options for this 4-core laptop. Unit tests use a mocked Ollama HTTP
transport. Live inference is checked separately with the benchmark below.

Install Ollama from its official Windows installer, then in PowerShell:

```powershell
ollama pull qwen3:4b
ollama run qwen3:4b
```

In another terminal, launch the API and check `http://127.0.0.1:8000/api/llm/status`.
Set `OLLAMA_MODEL`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_MAX_TOKENS`,
`OLLAMA_REQUEST_TIMEOUT_SECONDS`, and `OLLAMA_KEEP_ALIVE` in `.env` to adjust the
local inference budget. Benchmark latency and memory with the actual resume/job prompts
before increasing context or switching to a larger model.

### Inference endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/llm/status` | Ollama reachable and model installed (does **not** prove inference works) |
| `GET /api/llm/runtime` | Models loaded in Ollama and whether each is CPU-only (`size_vram == 0`) |
| `POST /api/llm/generate` | `{"prompt", "system"?}` → `{"content", "metrics", ...}` |
| `POST /api/llm/generate-json` | `{"prompt", "schema", "system"?}` → `{"data", "metrics", ...}` |

`metrics` holds Ollama's own timings: model load, prompt and generation time, token counts
and tokens/second. Errors: `503` when Ollama is unreachable or the model is not pulled,
`502` when the model returns malformed or non-object JSON, `422` for an empty prompt or schema.

### Inference validation and benchmark

```powershell
pip install -r requirements-dev.txt   # adds psutil for CPU/memory sampling
python -m app.benchmarks.inference --repeats 3 --concurrency 3
```

This starts the API in a uvicorn subprocess (with a temporary data directory, so the real
database is untouched), unloads the model to measure a true cold start, and sends real
requests through the HTTP endpoints. It checks connectivity, that the model is installed, cold
inference, CPU-only placement (from Ollama's `/api/ps`), schema-valid JSON, repeated
and concurrent requests, and that the app degrades cleanly when Ollama is unreachable.
Reports are written to `data/benchmarks/inference_<timestamp>.md` and `.json`. The command
exits `0` only when every check passes; a health check alone never counts as success.
`tests/test_llm_inference.py` covers the same paths with a mocked Ollama.

## Native Windows setup (without Docker)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
pytest -q
```

Tests always use a temporary, throwaway database (`tests/conftest.py`), so `pytest` never
writes to `data\database\job_hunter.db` or to the Docker volume. To run the suite inside the
production image as well:

```powershell
docker run --rm --user root --entrypoint sh -v "${PWD}\tests:/app/tests:ro" job-hunter:latest `
  -c "pip install -q 'pytest>=8.3,<9' 'psutil>=6.0,<8' && python -m pytest -q -p no:cacheprovider tests"
```

## Run Phase 1

Start the API:

```powershell
python run.py api
```

Start the dashboard in a second terminal:

```powershell
.\\.venv\\Scripts\\Activate.ps1
python run.py dashboard
```

Open `http://127.0.0.1:8501`. The API documentation is at
`http://127.0.0.1:8000/docs`.
