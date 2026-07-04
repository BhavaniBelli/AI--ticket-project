

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import requests

logger = logging.getLogger(__name__)

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TIMEOUT = 30

PLANNER_SYSTEM_PROMPT = """You translate natural-language questions about a support-ticket table into a JSON query plan. Reply with ONLY the JSON object — no prose, no markdown fences.

{schema}

Plan format:
{{
  "intent": "count" | "list" | "aggregate" | "group_rank",
  "filters": [{{"column": <col>, "op": "eq|neq|gt|gte|lt|lte|in|not_in|contains|is_null|not_null", "value": <val>}}],
  "metric": {{"column": <numeric col or null>, "agg": "mean|sum|min|max|median|count"}},
  "group_by": <col>,
  "rank": {{"order": "asc|desc", "limit": <int>}},
  "sort_by": {{"column": <col>, "order": "asc|desc"}}
}}

Rules:
- "unresolved" means status != Resolved (i.e. Open or Escalated). Use {{"column":"status","op":"neq","value":"Resolved"}}.
- "not resolved within N hours" on resolved sets means resolution_time_hrs > N; for still-open tickets use age_hrs > N.
- Questions like "which agent has the most/least X" -> intent group_rank, group_by agent_id, rank limit 1 (or 3 for "top").
- Averages/means -> intent aggregate with agg "mean".
- "show/list/which tickets" -> intent list.
- Only use columns from the schema. Omit keys that don't apply.

Examples:
Q: How many tickets are currently open?
{{"intent":"count","filters":[{{"column":"status","op":"eq","value":"Open"}}]}}
Q: Which agent has the lowest average customer rating?
{{"intent":"group_rank","group_by":"agent_id","metric":{{"column":"customer_rating","agg":"mean"}},"rank":{{"order":"asc","limit":1}}}}
Q: Show me all Critical tickets not resolved within 12 hours.
{{"intent":"list","filters":[{{"column":"priority","op":"eq","value":"Critical"}},{{"column":"status","op":"neq","value":"Resolved"}},{{"column":"age_hrs","op":"gt","value":12}}],"sort_by":{{"column":"age_hrs","order":"desc"}}}}
"""

ANSWER_SYSTEM_PROMPT = (
    "You are a support-analytics assistant. Given a user's question and the "
    "structured result of a database query, answer in 1-2 plain sentences. "
    "State numbers exactly as given. Do not invent data."
)


# --------------------------------------------------------------------- #
# Provider calls
# --------------------------------------------------------------------- #
def _chat_groq(system: str, user: str) -> str:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={
            "model": GROQ_MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _chat_ollama(system: str, user: str) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _chat(system: str, user: str) -> str:
    if PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set")
        return _chat_groq(system, user)
    if PROVIDER == "ollama":
        return _chat_ollama(system, user)
    raise RuntimeError(f"LLM provider '{PROVIDER}' disabled")


def llm_available() -> bool:
    if PROVIDER == "groq":
        return bool(GROQ_API_KEY)
    return PROVIDER == "ollama"


def _extract_json(text: str) -> dict[str, Any]:
    """Tolerate markdown fences / stray prose around the JSON object."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"No JSON object found in LLM output: {text[:200]}")
    return json.loads(match.group(0))


# --------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------- #
def plan_query(question: str, schema: str) -> tuple[dict[str, Any], str]:
    """
    Return (plan, mode). mode is 'llm' or 'fallback'.
    Falls back to the rule-based parser if the LLM is unavailable or errors.
    """
    if llm_available():
        try:
            raw = _chat(PLANNER_SYSTEM_PROMPT.format(schema=schema), question)
            return _extract_json(raw), "llm"
        except Exception as exc:  # noqa: BLE001 — degrade, don't 500
            logger.warning("LLM planning failed (%s); using fallback parser", exc)
    return fallback_plan(question), "fallback"


def phrase_answer(question: str, result: dict[str, Any], plan: dict[str, Any]) -> str | None:
    """Second LLM pass: turn the structured result into a short sentence."""
    if not llm_available():
        return None
    try:
        payload = json.dumps({"question": question, "plan": plan, "result": result},
                             default=str)[:6000]
        return _chat(ANSWER_SYSTEM_PROMPT, payload).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM answer phrasing failed (%s)", exc)
        return None


# --------------------------------------------------------------------- #
# Rule-based fallback parser (keyword heuristics — clearly labeled)
# --------------------------------------------------------------------- #
_CATEGORIES = {"billing": "Billing", "technical": "Technical", "general": "General"}
_PRIORITIES = {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"}
_STATUSES = {"open": "Open", "resolved": "Resolved", "escalated": "Escalated"}


def fallback_plan(question: str) -> dict[str, Any]:
    """Best-effort keyword parser used when no LLM is reachable.

    Handles the common query shapes (counts, averages, agent rankings,
    filtered listings). It is intentionally simple — the LLM path is the
    primary mechanism; this exists so the API never hard-fails.
    """
    q = question.lower()
    filters: list[dict[str, Any]] = []

    for word, value in _PRIORITIES.items():
        if re.search(rf"\b{word}\b", q):
            filters.append({"column": "priority", "op": "eq", "value": value})
            break
    for word, value in _CATEGORIES.items():
        if re.search(rf"\b{word}\b", q):
            filters.append({"column": "category", "op": "eq", "value": value})
            break

    if "unresolved" in q or "not resolved" in q or "not been resolved" in q:
        filters.append({"column": "status", "op": "neq", "value": "Resolved"})
    else:
        for word, value in _STATUSES.items():
            if re.search(rf"\b{word}\b", q):
                filters.append({"column": "status", "op": "eq", "value": value})
                break

    hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours|hrs|hour|h)\b", q)

    agent_match = re.search(r"\bagt-\d+\b", q)
    if agent_match:
        filters.append({"column": "agent_id", "op": "eq",
                        "value": agent_match.group(0).upper()})

    # Agent rankings: "which agent has the lowest average rating"
    if "agent" in q and any(w in q for w in ("most", "least", "lowest", "highest", "best", "worst")):
        asc = any(w in q for w in ("least", "lowest", "worst"))
        if "rating" in q:
            metric = {"column": "customer_rating", "agg": "mean"}
        elif "resolution" in q:
            metric = {"column": "resolution_time_hrs", "agg": "mean"}
        elif "response" in q:
            metric = {"column": "response_time_hrs", "agg": "mean"}
        else:
            metric = {"column": None, "agg": "count"}
        return {"intent": "group_rank", "group_by": "agent_id", "filters": filters,
                "metric": metric, "rank": {"order": "asc" if asc else "desc", "limit": 3}}

    # Averages
    if "average" in q or "avg" in q or "mean" in q:
        if "rating" in q:
            col = "customer_rating"
        elif "response" in q:
            col = "response_time_hrs"
        else:
            col = "resolution_time_hrs"
        return {"intent": "aggregate", "filters": filters,
                "metric": {"column": col, "agg": "mean"}}

    # Listings
    if any(w in q for w in ("show", "list", "which tickets", "what tickets", "give me")):
        if hours:
            filters.append({"column": "age_hrs", "op": "gt", "value": float(hours.group(1))})
        return {"intent": "list", "filters": filters,
                "sort_by": {"column": "created_at", "order": "desc"}}

    # Default: count
    if hours:
        filters.append({"column": "age_hrs", "op": "gt", "value": float(hours.group(1))})
    return {"intent": "count", "filters": filters}
