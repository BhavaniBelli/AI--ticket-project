

from __future__ import annotations

from typing import Any

import pandas as pd

FILTERABLE_COLUMNS = {
    "ticket_id", "category", "priority", "status", "agent_id",
    "response_time_hrs", "resolution_time_hrs", "customer_rating",
    "created_at", "age_hrs", "issue_summary",
}
NUMERIC_COLUMNS = {"response_time_hrs", "resolution_time_hrs", "customer_rating", "age_hrs"}
ALLOWED_OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains", "is_null", "not_null"}
ALLOWED_AGGS = {"mean", "sum", "min", "max", "median", "count"}
ALLOWED_INTENTS = {"count", "list", "aggregate", "group_rank"}
LIST_COLUMNS_DEFAULT = [
    "ticket_id", "created_at", "category", "priority", "status",
    "response_time_hrs", "resolution_time_hrs", "agent_id",
    "customer_rating", "issue_summary",
]
MAX_LIST_ROWS = 50


class PlanError(ValueError):
    """Raised when a query plan fails validation."""


# --------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------- #
def validate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise PlanError("Plan must be a JSON object.")

    intent = plan.get("intent")
    if intent not in ALLOWED_INTENTS:
        raise PlanError(f"Unknown intent {intent!r}. Allowed: {sorted(ALLOWED_INTENTS)}")

    filters = plan.get("filters") or []
    if not isinstance(filters, list):
        raise PlanError("filters must be a list.")
    for f in filters:
        if not isinstance(f, dict):
            raise PlanError("Each filter must be an object.")
        col, op = f.get("column"), f.get("op")
        if col not in FILTERABLE_COLUMNS:
            raise PlanError(f"Cannot filter on column {col!r}.")
        if op not in ALLOWED_OPS:
            raise PlanError(f"Unknown filter op {op!r}.")
        if op not in ("is_null", "not_null") and "value" not in f:
            raise PlanError(f"Filter on {col!r} with op {op!r} needs a value.")

    if intent in ("aggregate", "group_rank"):
        metric = plan.get("metric")
        if not isinstance(metric, dict):
            raise PlanError(f"Intent {intent!r} requires a metric object.")
        if metric.get("agg") not in ALLOWED_AGGS:
            raise PlanError(f"Unknown aggregation {metric.get('agg')!r}.")
        mcol = metric.get("column")
        if metric["agg"] != "count" and mcol not in NUMERIC_COLUMNS:
            raise PlanError(f"Aggregation {metric['agg']!r} needs a numeric column, got {mcol!r}.")

    if intent == "group_rank":
        if plan.get("group_by") not in FILTERABLE_COLUMNS:
            raise PlanError(f"Cannot group by {plan.get('group_by')!r}.")

    return plan


# --------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------- #
def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    for f in filters:
        col, op = f["column"], f["op"]
        val = f.get("value")
        series = df[col]

        if op == "eq":
            if series.dtype == object and isinstance(val, str):
                df = df[series.str.lower() == str(val).lower()]
            else:
                df = df[series == val]
        elif op == "neq":
            if series.dtype == object and isinstance(val, str):
                df = df[series.str.lower() != str(val).lower()]
            else:
                df = df[series != val]
        elif op == "gt":
            df = df[series > float(val)]
        elif op == "gte":
            df = df[series >= float(val)]
        elif op == "lt":
            df = df[series < float(val)]
        elif op == "lte":
            df = df[series <= float(val)]
        elif op == "in":
            vals = [str(v).lower() for v in (val if isinstance(val, list) else [val])]
            df = df[series.astype(str).str.lower().isin(vals)]
        elif op == "not_in":
            vals = [str(v).lower() for v in (val if isinstance(val, list) else [val])]
            df = df[~series.astype(str).str.lower().isin(vals)]
        elif op == "contains":
            df = df[series.astype(str).str.contains(str(val), case=False, na=False)]
        elif op == "is_null":
            df = df[series.isna()]
        elif op == "not_null":
            df = df[series.notna()]
    return df


def _records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    out = df[columns].copy()
    if "created_at" in out.columns:
        out["created_at"] = out["created_at"].dt.strftime("%Y-%m-%d %H:%M")
    out = out.astype(object).where(pd.notna(out), None)
    return out.to_dict(orient="records")


def execute_plan(df: pd.DataFrame, plan: dict[str, Any]) -> dict[str, Any]:
    """Execute a validated plan. Returns a structured result payload."""
    plan = validate_plan(plan)
    filtered = _apply_filters(df, plan.get("filters") or [])
    intent = plan["intent"]

    if intent == "count":
        return {"type": "count", "value": int(len(filtered)), "matched_rows": int(len(filtered))}

    if intent == "list":
        cols = [c for c in (plan.get("columns") or LIST_COLUMNS_DEFAULT) if c in df.columns]
        if not cols:
            cols = LIST_COLUMNS_DEFAULT
        sort = plan.get("sort_by")
        if isinstance(sort, dict) and sort.get("column") in df.columns:
            filtered = filtered.sort_values(
                sort["column"], ascending=sort.get("order", "asc") == "asc"
            )
        limit = int((plan.get("rank") or {}).get("limit") or MAX_LIST_ROWS)
        limit = max(1, min(limit, MAX_LIST_ROWS))
        return {
            "type": "list",
            "matched_rows": int(len(filtered)),
            "returned_rows": int(min(len(filtered), limit)),
            "rows": _records(filtered.head(limit), cols),
        }

    if intent == "aggregate":
        metric = plan["metric"]
        if metric["agg"] == "count":
            value: float | int = int(len(filtered))
        else:
            series = filtered[metric["column"]].dropna()
            if series.empty:
                return {"type": "aggregate", "value": None, "matched_rows": 0,
                        "note": "No rows matched the filters (or all values were null)."}
            value = round(float(getattr(series, metric["agg"])()), 3)
        return {"type": "aggregate", "value": value, "matched_rows": int(len(filtered)),
                "metric": f'{metric["agg"]}({metric["column"]})'}

    # group_rank
    metric = plan["metric"]
    group_by = plan["group_by"]
    if metric["agg"] == "count":
        grouped = filtered.groupby(group_by).size()
    else:
        grouped = filtered.groupby(group_by)[metric["column"]].agg(metric["agg"])
    grouped = grouped.dropna()
    rank = plan.get("rank") or {}
    ascending = rank.get("order", "desc") == "asc"
    limit = max(1, min(int(rank.get("limit") or 10), 50))
    grouped = grouped.sort_values(ascending=ascending).head(limit)
    return {
        "type": "group_rank",
        "metric": f'{metric["agg"]}({metric.get("column") or "*"}) by {group_by}',
        "groups": [
            {group_by: str(k), "value": round(float(v), 3)} for k, v in grouped.items()
        ],
    }
