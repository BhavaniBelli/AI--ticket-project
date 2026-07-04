

from __future__ import annotations

import pandas as pd

STALE_HIGH_PRIORITY_HOURS = 24.0
IQR_MULTIPLIER = 1.5
LOW_RATING_THRESHOLD = 2.75
MIN_TICKETS_FOR_AGENT_FLAG = 10


def _iqr_upper_fence(series: pd.Series, k: float = IQR_MULTIPLIER) -> float:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    return float(q3 + k * (q3 - q1))


def _ticket_rows(df: pd.DataFrame, extra: list[str] | None = None) -> list[dict]:
    cols = ["ticket_id", "created_at", "category", "priority", "status",
            "response_time_hrs", "resolution_time_hrs", "agent_id", "issue_summary"]
    cols += extra or []
    out = df[[c for c in cols if c in df.columns]].copy()
    out["created_at"] = out["created_at"].dt.strftime("%Y-%m-%d %H:%M")
    out = out.astype(object).where(pd.notna(out), None)
    return out.to_dict(orient="records")


def detect_resolution_outliers(df: pd.DataFrame) -> dict:
    """Resolved tickets whose resolution time is far beyond the typical spread."""
    resolved = df[df["resolution_time_hrs"].notna()]
    fence = _iqr_upper_fence(resolved["resolution_time_hrs"])
    hits = resolved[resolved["resolution_time_hrs"] > fence].sort_values(
        "resolution_time_hrs", ascending=False
    )
    return {
        "id": "resolution_time_outliers",
        "title": "Abnormally long resolution times",
        "severity": "warning",
        "method": f"IQR rule: resolution_time_hrs > Q3 + {IQR_MULTIPLIER}*IQR "
                  f"(threshold = {fence:.1f} h)",
        "count": int(len(hits)),
        "threshold_hrs": round(fence, 2),
        "tickets": _ticket_rows(hits.head(25)),
    }


def detect_stale_high_priority(df: pd.DataFrame) -> dict:
    """High/Critical tickets still unresolved more than 24h after creation.

    'Now' is anchored to the newest ticket timestamp because the dataset is
    a historical snapshot — using wall-clock time would flag everything.
    """
    mask = (
        df["priority"].isin(["High", "Critical"])
        & (df["status"] != "Resolved")
        & (df["age_hrs"] > STALE_HIGH_PRIORITY_HOURS)
    )
    hits = df[mask].sort_values(["priority_rank", "age_hrs"], ascending=[False, False])
    return {
        "id": "stale_high_priority",
        "title": "Unresolved High/Critical tickets older than 24h",
        "severity": "critical",
        "method": f"priority in (High, Critical) AND status != Resolved AND "
                  f"age > {STALE_HIGH_PRIORITY_HOURS:.0f}h (relative to dataset's latest timestamp)",
        "count": int(len(hits)),
        "tickets": _ticket_rows(hits.head(25), extra=["age_hrs"]),
    }


def detect_response_outliers(df: pd.DataFrame) -> dict:
    """First-response times far beyond the typical spread."""
    fence = _iqr_upper_fence(df["response_time_hrs"].dropna())
    hits = df[df["response_time_hrs"] > fence].sort_values(
        "response_time_hrs", ascending=False
    )
    return {
        "id": "response_time_outliers",
        "title": "Abnormally slow first responses",
        "severity": "warning",
        "method": f"IQR rule: response_time_hrs > Q3 + {IQR_MULTIPLIER}*IQR "
                  f"(threshold = {fence:.1f} h)",
        "count": int(len(hits)),
        "threshold_hrs": round(fence, 2),
        "tickets": _ticket_rows(hits.head(25)),
    }


def detect_low_rated_agents(df: pd.DataFrame) -> dict:
    """Agents whose average customer rating is significantly below the norm."""
    rated = df[df["customer_rating"].notna()]
    per_agent = rated.groupby("agent_id").agg(
        avg_rating=("customer_rating", "mean"),
        rated_tickets=("customer_rating", "count"),
    )
    flagged = per_agent[
        (per_agent["avg_rating"] < LOW_RATING_THRESHOLD)
        & (per_agent["rated_tickets"] >= MIN_TICKETS_FOR_AGENT_FLAG)
    ].sort_values("avg_rating")
    return {
        "id": "low_rated_agents",
        "title": "Agents with unusually low satisfaction",
        "severity": "info",
        "method": f"avg customer_rating < {LOW_RATING_THRESHOLD} over >= "
                  f"{MIN_TICKETS_FOR_AGENT_FLAG} rated tickets "
                  f"(overall avg = {rated['customer_rating'].mean():.2f})",
        "count": int(len(flagged)),
        "agents": [
            {"agent_id": idx, "avg_rating": round(row.avg_rating, 2),
             "rated_tickets": int(row.rated_tickets)}
            for idx, row in flagged.iterrows()
        ],
    }


def run_all(df: pd.DataFrame) -> dict:
    detectors = [
        detect_stale_high_priority,
        detect_resolution_outliers,
        detect_response_outliers,
        detect_low_rated_agents,
    ]
    results = [d(df) for d in detectors]
    return {
        "total_anomalies": sum(r["count"] for r in results),
        "detectors": results,
    }
