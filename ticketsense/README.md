# TicketSense — AI-Powered Support Ticket Intelligence

An end-to-end AI system over a 500-row customer support ticket dataset. It ingests the CSV, answers **natural-language questions** using an LLM, **detects anomalies** with explainable statistical rules, and exposes everything through a **REST API and a web dashboard** — started with a single command.

![Stack](https://img.shields.io/badge/Python-3.10%2B-blue) ![API](https://img.shields.io/badge/FastAPI-REST-green) ![LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama-orange)

---

## 1. Quick start

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd ticketsense

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure the LLM (free tier — takes 1 minute)
cp .env.example .env
# open .env and paste your free Groq key from https://console.groq.com/keys

# 5. Run (single command)
uvicorn main:app --reload
```

Open **http://localhost:8000** for the dashboard, **http://localhost:8000/docs** for interactive API docs (Swagger).

### Running in VS Code

1. `File → Open Folder…` and select this project folder.
2. Open the built-in terminal (`` Ctrl+` ``) and run steps 2–5 above.
3. (Recommended) `Ctrl+Shift+P → Python: Select Interpreter → .venv` so linting matches the environment.
4. `Ctrl+Click` the `http://localhost:8000` link printed by uvicorn.

### LLM provider options (all zero-cost)

| Mode | Setup | Notes |
|---|---|---|
| **Groq (default)** | Set `GROQ_API_KEY` in `.env` | Free tier, fast Llama 3.1 inference. Recommended. |
| **Ollama (local)** | `LLM_PROVIDER=ollama`, run `ollama pull llama3.2` | Fully offline, no key. |
| **No LLM** | `LLM_PROVIDER=none` | Degrades to a rule-based parser — the system stays functional even with zero connectivity. |

---

## 2. Architecture

```
                       ┌────────────────────────────────────────────┐
  Browser ──────────►  │  FastAPI (main.py)                         │
  (dashboard, /docs)   │                                            │
                       │  GET  /api/health      system status       │
                       │  POST /api/query       NL → answer         │
                       │  GET  /api/anomalies   anomaly report      │
                       │  GET  /api/stats       dashboard metrics   │
                       │  GET  /api/tickets     filtered listing    │
                       └───────┬──────────────────────┬─────────────┘
                               │                      │
                     ┌─────────▼─────────┐  ┌─────────▼──────────┐
                     │ llm.py            │  │ anomalies.py       │
                     │ NL → JSON plan    │  │ 4 explainable      │
                     │ (Groq / Ollama /  │  │ detectors (IQR +   │
                     │  rule fallback)   │  │ business rules)    │
                     └─────────┬─────────┘  └─────────┬──────────┘
                               │ validated plan       │
                     ┌─────────▼──────────────────────▼──────────┐
                     │ query_engine.py — allow-listed executor   │
                     │ data_store.py   — pandas DataFrame (CSV)  │
                     └───────────────────────────────────────────┘
```

### Key design decisions (and why)

**1. Text → query plan → pandas, never text → code.**
The LLM does not write SQL or Python. It emits a small JSON *query plan* (`intent`, `filters`, `metric`, `group_by`, `rank`) which is validated against an allow-list of columns, operators, and aggregations, then executed by `query_engine.py`. A hallucinated or malicious plan simply fails validation with a clear error — the LLM's blast radius is zero. This is safer than text-to-SQL and far safer than executing generated code.

**2. Two-pass LLM usage.**
Pass 1 (planning) runs at `temperature=0` with few-shot examples for determinism. Pass 2 phrases the *already-computed* structured result into a sentence, so the numbers in the answer come from pandas, not from the model — eliminating numeric hallucination.

**3. Graceful degradation.**
If the LLM is unreachable (no key, rate limit, network down) the system falls back to a keyword-based parser and templated answers, clearly labeled `"mode": "fallback"` in the response and in the UI badge. The evaluator can run the whole system with zero external calls.

**4. Explainable anomaly detection.**
Statistical detectors use Tukey's IQR fences rather than z-scores because response/resolution times are right-skewed (z-scores get distorted by the very outliers you're hunting). Every finding ships with its rule and threshold, so it's auditable rather than a black-box score. "Now" is anchored to the newest ticket timestamp — the dataset is a historical snapshot, so wall-clock time would flag everything as stale.

**5. In-memory pandas over a database.**
500 rows reload in milliseconds; a database adds operational overhead with no benefit at this scale. The `TicketStore` abstraction isolates ingestion so swapping to SQLite/Postgres later touches one file. (Scaling path discussed in §6.)

---

## 3. API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Status, uptime, rows loaded, LLM availability |
| `/api/query` | POST | Natural-language question → answer + executed plan |
| `/api/anomalies` | GET | All four detectors with flagged tickets & evidence |
| `/api/stats` | GET | Headline stats powering the dashboard |
| `/api/tickets` | GET | Filtered listing (`?status=Open&priority=High`) |

### Example: natural-language query

```bash
curl -s -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many critical tickets are unresolved?"}'
```

```json
{
  "question": "How many critical tickets are unresolved?",
  "answer": "There are 31 Critical tickets that are still unresolved.",
  "mode": "llm",
  "plan": {
    "intent": "count",
    "filters": [
      {"column": "priority", "op": "eq", "value": "Critical"},
      {"column": "status", "op": "neq", "value": "Resolved"}
    ]
  },
  "result": {"type": "count", "value": 31, "matched_rows": 31},
  "latency_ms": 412
}
```

Every response includes the **executed plan** — full transparency into how the answer was produced.

### More example queries (actual outputs on this dataset)

| Question | Answer |
|---|---|
| How many tickets are currently open? | **111** |
| Which agent has the lowest average customer rating? | **AGT-08 (3.48★)** |
| What is the average customer rating for Technical tickets? | **3.74** |
| Which agent resolved the most tickets? | **AGT-09 and AGT-12 (37 each)** |
| Show me all Critical tickets not resolved within 12 hours | **31 tickets listed** |
| Average resolution time for Billing tickets | **16.34 hours** |

### Example: anomaly report

```bash
curl -s http://localhost:8000/api/anomalies
```

Findings on this dataset:

| Detector | Rule | Findings |
|---|---|---|
| Stale High/Critical | unresolved > 24h (vs. dataset's latest timestamp) | **80 tickets** |
| Resolution-time outliers | IQR: > Q3 + 1.5·IQR (48.1 h) | **21 tickets** |
| First-response outliers | IQR: > Q3 + 1.5·IQR (7.7 h) | 0 |
| Low-rated agents | avg rating < 2.75 over ≥ 10 rated tickets | 0 |

---

## 4. Dashboard

The UI at `/` provides:

- **Query console** — ask anything in plain English; sample-query chips; every answer shows the LLM/fallback mode badge, latency, result table, and the collapsible executed query plan.
- **KPI strip** — totals, open/escalated counts, unresolved-critical alert, averages.
- **Charts** — status donut, priority distribution, per-agent average rating (Chart.js).
- **Anomaly feed** — all four detectors with severity coloring, rule descriptions, and expandable flagged-ticket tables.

---

## 5. Project structure

```
ticketsense/
├── main.py               # FastAPI app: routing, validation, error handling
├── app/
│   ├── data_store.py     # CSV ingestion, cleaning, schema metadata
│   ├── llm.py            # Groq/Ollama clients, planner + answer prompts, fallback parser
│   ├── query_engine.py   # plan validation (allow-lists) + pandas execution
│   └── anomalies.py      # four explainable detectors
├── static/index.html     # dashboard UI (single file, Chart.js via CDN)
├── data/support_tickets.csv
├── requirements.txt
└── .env.example
```

## 6. Known limitations & next steps

- **Single-turn queries only.** No conversational follow-ups ("…and only for Billing?"). Next step: keep a short plan history and let the LLM amend the previous plan.
- **Plan expressiveness.** The plan grammar covers filters, aggregations, and group-rankings but not joins, multi-metric comparisons, or date bucketing ("per week"). Deliberate trade-off: a small grammar is fully validatable.
- **Fallback parser is intentionally simple.** It covers the common query shapes; unusual phrasing needs the LLM path.
- **Semantic search over `issue_summary`** is keyword `contains` only. With more time: embed summaries (sentence-transformers) for similarity queries like "tickets about login problems".
- **Scale.** In-memory pandas is right for 500 rows; at millions of rows, swap `query_engine` execution to DuckDB/Postgres (the plan format maps 1:1 to SQL), add caching, and paginate.
- **No auth/rate limiting** — out of scope for a prototype; would front with an API gateway in production.

## 7. Tools used

- **Python 3.10+, FastAPI, Uvicorn, pandas** — API and data layer
- **Groq free tier (Llama-3.1-8B-Instant)** or **Ollama** — NL understanding & answer phrasing
- **Chart.js** — dashboard visualizations
