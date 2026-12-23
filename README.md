# 🧪 Flaky Test Finder – AI-Powered Test Reliability Analyzer

Detects flaky automated tests from historical execution results, separates **evidence** from **suspected root causes**, recommends fixes and produces CSV/PDF reliability reports. Orchestrated as a real **LangGraph `StateGraph`** with five cooperating agents; deterministic rules always run first and an LLM is strictly optional.

![Dashboard](docs/dashboard-overview.png)

## Problem statement

A *flaky* test passes and fails on the same code. Flakiness erodes trust in CI, hides real regressions and wastes engineering time on re-runs. Teams usually discover flaky tests anecdotally. This tool finds them systematically from run history and answers *why* and *what to do*, while being careful not to mislabel genuinely broken tests as flaky:

| Behaviour | Verdict |
|---|---|
| never fails | Stable |
| never passes (even at 100 % failure rate) | **Consistently Failing** – not flaky |
| one clean switch (`PPPPFFFF`) | regression → Consistently Failing; (`FFFFPPPP`) → recovered → Stable |
| repeated PASS↔FAIL switching | **Potentially / Highly Flaky** (score 0–100) |
| fewer than *N* runs (default 5) | Insufficient Data |

## Architecture

```mermaid
flowchart LR
  UI[Streamlit dashboard<br/>app.py] --> WF
  API[FastAPI<br/>main.py] --> WF
  subgraph WF[LangGraph StateGraph · graph/workflow.py]
    direction LR
    C[1 Collector<br/>parse + validate] -->|valid| D[2 Detector<br/>rules + score]
    C -->|invalid| X[invalid_input<br/>error report]
    D -->|flaky tests found| F[3 Failure Analyzer<br/>evidence vs suspected]
    D -->|none flaky| R
    F --> RC[4 Recommendation]
    RC --> R[5 Report Generator<br/>CSV + PDF]
  end
  F -. optional .-> LLM[(LLM via LangChain)]
  RC -. optional .-> LLM
  WF --> S[(services/<br/>data_processor · scoring · llm)]
```

### LangGraph workflow

`Input → Data Validation → Flaky Detection → Failure Analysis → Recommendations → Report`

* **Shared state** – `graph/state.py` (`FlakyState`, a `TypedDict`; `warnings` and `trace` use additive reducers).
* **Conditional edge 1** – invalid/empty/mis-shaped data routes to `invalid_input` and stops; nothing is analysed.
* **Conditional edge 2** – if no test is flaky, failure analysis and recommendations (the LLM-capable stages) are skipped.
* Each agent is a graph node (`agents/*.py`); the compiled graph is exercised by `tests/test_workflow.py`.

### Agents

| # | Agent | Responsibility |
|---|---|---|
| 1 | `collector` | Parse CSV/JSON, normalise columns & statuses, validate, de-duplicate |
| 2 | `detector` | Pass/fail rate, frequency, PASS↔FAIL transitions, flakiness score, classification |
| 3 | `failure_analyzer` | Error-signature matching + environment/duration/burst analysis → **Evidence** and **Suspected causes** with confidence |
| 4 | `recommendation` | Playbook of fixes (waits, isolation, test data, retry strategy, locators, network, environment) |
| 5 | `report_generator` | Summary, per-test details, CSV + PDF |

### Flakiness score

```
score = 100 × (0.6 × flip_rate + 0.4 × balance)
flip_rate = PASS↔FAIL transitions / (runs − 1)      balance = 2 × min(pass_rate, fail_rate)
```
Tests with ≥ 2 switches are *Highly Flaky* at ≥ 60, otherwise *Potentially Flaky*. Single-switch and one-sided histories score 0. Everything is explainable: each test carries a one-sentence `explanation`.

## Technology stack

Python 3.11+ · LangGraph · LangChain (optional OpenAI / Anthropic) · Pandas · FastAPI · Streamlit · Plotly · ReportLab · Pytest

## Installation

```bash
git clone <your-repo-url> flaky-test-finder && cd flaky-test-finder
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # 67 tests
```

### Run

```bash
streamlit run app.py           # dashboard  -> http://localhost:8501  (sample data loads immediately)
python main.py                 # REST API   -> http://127.0.0.1:8000/docs
```

API: `GET /health` · `GET /analyze/sample` · `POST /analyze` (multipart `file`, query `min_runs`, `use_llm`) · `POST /report?format=csv|pdf`

```bash
curl -F "file=@data/sample_test_results.csv" "http://127.0.0.1:8000/report?format=pdf" -o report.pdf
```

## Configuration

The tool is fully functional **without any API key**. To add LLM commentary, copy `.env.example` to `.env`:

```env
LLM_PROVIDER=openai          # or anthropic
OPENAI_API_KEY=...           # keys are read only from the environment
LLM_MODEL=                   # optional override
```
then `pip install langchain-openai` (or `langchain-anthropic`) and tick **Enrich with LLM analysis**.

Safety: keys are never logged, returned by the API or rendered in the UI; error text is scrubbed of key-like strings; an LLM outage (auth, network, rate limit) degrades gracefully to the rule-based result with a warning. Only aggregated error messages are sent to the LLM.

## Input format

| Column | Required | Notes |
|---|---|---|
| `test_name`, `execution_id`, `timestamp`, `status` | ✅ | status: PASS/FAIL/SKIP (synonyms like passed/failed/error accepted) |
| `duration`, `error_message`, `environment` | optional | enable timing and environment evidence |

CSV, or JSON as a list of objects / `{"results": [...]}`. Column aliases (`test`, `run_id`, `result`, `env`…) are recognised. Invalid rows are dropped with a warning; unusable files return a clear error.

```csv
test_name,execution_id,timestamp,status,duration,error_message,environment
tests/checkout/test_payment.py::test_checkout_payment_flow,build-1001,2026-12-01T08:03:00Z,FAIL,8120,502 Bad Gateway from payments-api,ci-chrome
tests/auth/test_login.py::test_login_valid_user,build-1001,2026-12-01T08:01:00Z,PASS,3333,,ci-chrome
```
`data/sample_test_results.csv` (14 tests × 24 builds, 315 rows) contains stable, flaky (network, timing, locator, data, race, environment), consistently failing, regression, recovered and insufficient-history tests. The **Stored history** source keeps uploaded runs in `data/history.csv` (git-ignored, de-duplicated).

## Example output (sample dataset)

```
Highly Flaky        74.3  test_checkout_payment_flow       -> Network / API instability
Highly Flaky        67.2  test_dashboard_widgets_load      -> Timing / synchronization
Potentially Flaky   37.5  test_inventory_concurrent_update -> Race condition
Potentially Flaky   34.2  test_export_report_pdf           -> Environment instability
Potentially Flaky   17.1  test_add_to_cart_button          -> Browser / element locator
Potentially Flaky   17.1  test_create_user_unique_email    -> Test data dependency
Potentially Flaky    8.6  test_password_reset_email        -> Timing / synchronization
Consistently Failing 0.0  test_legacy_tax_calc  (never passes)   test_payment_refund (regression)
Insufficient Data    0.0  test_new_profile_page (3 runs)
Stable: test_login_valid_user, test_logout, test_search_products, test_order_history_pagination (recovered)
Reliability (pass rate): 75.6 %
```

Excerpt of a per-test analysis:

```
test_export_report_pdf  – Potentially Flaky (34.2)
  Evidence (measured):
    • 4/4 failures (100%) occurred in 'staging' (fail rate 50% there vs 0% elsewhere).
    • 4/4 error messages match environment instability signatures.
  Suspected causes (hypotheses):  Environment instability – high confidence
  Recommendations: [High] Compare resources of the failing environment … [High] Add an environment health check …
```

## Screenshots

| Overview | Execution history | Root causes |
|---|---|---|
| ![](docs/dashboard-overview.png) | ![](docs/history.png) | ![](docs/root-causes.png) |

## Project structure

```
app.py  main.py  requirements.txt  .env.example
agents/    collector · detector · failure_analyzer · recommendation · report_generator
graph/     state.py · workflow.py
services/  data_processor · scoring · llm
data/      sample_test_results.csv
reports/   generated CSV/PDF (git-ignored)
tests/     test_scoring · test_detector · test_workflow
```

## Testing

`pytest -q` covers stable / flaky / consistently-failing / insufficient-history detection, missing and invalid columns, JSON & CSV parsing, score bounds and monotonicity, the compiled LangGraph (nodes, conditional branches, trace order), LLM failure fallback without key leakage, per-test failure-analysis error isolation, report generation (CSV/PDF) and the REST API.

## Future enhancements

* Ingest JUnit XML / Allure / Playwright & pytest JSON reports directly; CI/GitHub Actions connector
* Statistical significance (Wilson interval) and Bayesian flake probability
* Correlate flakiness with commits / code changes to confirm "no relevant change"
* Persistent store (SQLite/Postgres) and LangGraph checkpointing
* Auto-quarantine PRs and Slack/Jira alerts
* Embedding-based clustering of stack traces; LLM-generated patch suggestions
