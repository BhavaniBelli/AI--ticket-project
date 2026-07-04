"""
TicketSense — AI-powered support ticket intelligence.

Single-command start:  uvicorn main:app --reload
Serves the REST API under /api/* and the dashboard UI at /.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

try:  # load .env before app.llm reads provider settings
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional; env vars still work
    pass

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import anomalies, llm
from app.data_store import get_store
from app.query_engine import PlanError, execute_plan

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ticketsense")

app = FastAPI(
    title="TicketSense API",
    description="Natural-language analytics and anomaly detection over a "
                "customer-support ticket dataset.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
START_TIME = time.time()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["How many critical tickets are unresolved?"])


# --------------------------------------------------------------------- #
# Deterministic answer templating (used when the LLM phrasing pass is off)
# --------------------------------------------------------------------- #
def template_answer(result: dict) -> str:
    rtype = result.get("type")
    if rtype == "count":
        return f"{result['value']} ticket(s) match your question."
    if rtype == "aggregate":
        if result.get("value") is None:
            return "No matching data was found for that question."
        return f"The {result.get('metric', 'value')} over {result['matched_rows']} matching ticket(s) is {result['value']}."
    if rtype == "group_rank":
        groups = result.get("groups") or []
        if not groups:
            return "No matching groups were found."
        top = groups[0]
        key = next(k for k in top if k != "value")
        return f"Top result: {top[key]} with {result.get('metric', 'value')} = {top['value']}."
    if rtype == "list":
        return f"Found {result['matched_rows']} matching ticket(s); showing {result['returned_rows']}."
    return "Query executed."


# --------------------------------------------------------------------- #
# API endpoints
# --------------------------------------------------------------------- #
@app.get("/api/health", tags=["system"])
def health() -> dict:
    store = get_store()
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "tickets_loaded": int(len(store.df)),
        "llm_provider": llm.PROVIDER,
        "llm_available": llm.llm_available(),
        "dataset_reference_time": str(store.dataset_now),
    }


@app.post("/api/query", tags=["intelligence"])
def nl_query(body: QueryRequest) -> dict:
    """Answer a natural-language question about the ticket data.

    Pipeline: question -> LLM query plan (JSON) -> validation -> pandas
    execution -> LLM answer phrasing. If the LLM is unreachable the
    system degrades to a rule-based parser and templated answers.
    """
    store = get_store()
    t0 = time.time()

    plan, mode = llm.plan_query(body.question, store.schema_prompt())
    try:
        result = execute_plan(store.df, plan)
    except PlanError as exc:
        # One retry through the fallback parser before giving up.
        logger.warning("Plan rejected (%s); retrying with fallback parser", exc)
        plan, mode = llm.fallback_plan(body.question), "fallback"
        try:
            result = execute_plan(store.df, plan)
        except PlanError as exc2:
            raise HTTPException(
                status_code=422,
                detail=f"Could not translate that question into a valid query: {exc2}",
            ) from exc2

    answer = None
    if mode == "llm":
        answer = llm.phrase_answer(body.question, result, plan)
    if not answer:
        answer = template_answer(result)

    return {
        "question": body.question,
        "answer": answer,
        "mode": mode,                # "llm" or "fallback"
        "plan": plan,                # transparency: the executed query plan
        "result": result,
        "latency_ms": round((time.time() - t0) * 1000),
    }


@app.get("/api/anomalies", tags=["intelligence"])
def get_anomalies() -> dict:
    """Run all anomaly detectors and return flagged tickets with evidence."""
    return anomalies.run_all(get_store().df)


@app.get("/api/stats", tags=["data"])
def stats() -> dict:
    """Headline dataset statistics for the dashboard."""
    return get_store().summary_stats()


@app.get("/api/tickets", tags=["data"])
def tickets(
    status: str | None = None,
    priority: str | None = None,
    category: str | None = None,
    limit: int = 50,
) -> dict:
    """Simple filtered ticket listing (non-LLM path)."""
    plan: dict = {"intent": "list", "filters": [],
                  "rank": {"limit": max(1, min(limit, 50))},
                  "sort_by": {"column": "created_at", "order": "desc"}}
    for col, val in (("status", status), ("priority", priority), ("category", category)):
        if val:
            plan["filters"].append({"column": col, "op": "eq", "value": val})
    try:
        return execute_plan(get_store().df, plan)
    except PlanError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# --------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def warm_up() -> None:
    store = get_store()
    logger.info("TicketSense ready — %d tickets, LLM provider=%s (available=%s)",
                len(store.df), llm.PROVIDER, llm.llm_available())
