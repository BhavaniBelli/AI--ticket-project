

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "support_tickets.csv"

CATEGORICAL_VALUES: dict[str, list[str]] = {
    "category": ["Billing", "Technical", "General"],
    "priority": ["Low", "Medium", "High", "Critical"],
    "status": ["Open", "Resolved", "Escalated"],
}

# Priority order used for sorting / comparisons
PRIORITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}


class TicketStore:
    """In-memory, read-only store for the ticket dataset."""

    def __init__(self, csv_path: Path | str = DATA_PATH) -> None:
        self.csv_path = Path(csv_path)
        self.df = self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.csv_path}. "
                "Place support_tickets.csv inside the data/ directory."
            )

        df = pd.read_csv(self.csv_path)

        # Normalise column names defensively (schema doc vs. actual file)
        df.columns = [c.strip().lower() for c in df.columns]
        rename_map = {
            "resp_time_hrs": "response_time_hrs",
            "resol_time_hrs": "resolution_time_hrs",
            "cust_rating": "customer_rating",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # Typing
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        for col in ("response_time_hrs", "resolution_time_hrs"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["customer_rating"] = pd.to_numeric(df["customer_rating"], errors="coerce")

        # Trim whitespace on categoricals
        for col in ("category", "priority", "status", "agent_id", "ticket_id"):
            df[col] = df[col].astype(str).str.strip()

        # Derived helpers
        df["priority_rank"] = df["priority"].map(PRIORITY_RANK)
        now = df["created_at"].max()  # dataset is historical; anchor "now" to latest ticket
        df["age_hrs"] = (now - df["created_at"]).dt.total_seconds() / 3600.0

        logger.info("Loaded %d tickets from %s", len(df), self.csv_path)
        return df

    # ------------------------------------------------------------------ #
    @property
    def dataset_now(self) -> pd.Timestamp:
        """Reference 'now' — the newest ticket timestamp in the dataset."""
        return self.df["created_at"].max()

    def schema_prompt(self) -> str:
        """Compact schema description injected into the LLM planner prompt."""
        return (
            "Table: tickets (500 customer support tickets)\n"
            "Columns:\n"
            "- ticket_id (string, unique, e.g. TKT-001)\n"
            "- created_at (datetime)\n"
            "- category (one of: Billing, Technical, General)\n"
            "- priority (one of: Low, Medium, High, Critical)\n"
            "- status (one of: Open, Resolved, Escalated)\n"
            "- response_time_hrs (float, hours to first response)\n"
            "- resolution_time_hrs (float, null while unresolved)\n"
            "- customer_rating (int 1-5, null while unresolved)\n"
            "- agent_id (string, e.g. AGT-04)\n"
            "- issue_summary (free text)\n"
            f"Dataset reference time (treat as 'now'): {self.dataset_now}"
        )

    def summary_stats(self) -> dict:
        """Headline stats used by the dashboard."""
        df = self.df
        resolved = df[df["status"] == "Resolved"]
        return {
            "total_tickets": int(len(df)),
            "open": int((df["status"] == "Open").sum()),
            "resolved": int((df["status"] == "Resolved").sum()),
            "escalated": int((df["status"] == "Escalated").sum()),
            "critical_unresolved": int(
                ((df["priority"] == "Critical") & (df["status"] != "Resolved")).sum()
            ),
            "avg_response_hrs": round(float(df["response_time_hrs"].mean()), 2),
            "avg_resolution_hrs": round(float(resolved["resolution_time_hrs"].mean()), 2),
            "avg_rating": round(float(resolved["customer_rating"].mean()), 2),
            "by_status": df["status"].value_counts().to_dict(),
            "by_priority": df["priority"].value_counts().to_dict(),
            "by_category": df["category"].value_counts().to_dict(),
            "tickets_per_agent": df["agent_id"].value_counts().sort_index().to_dict(),
            "avg_rating_per_agent": {
                k: round(v, 2)
                for k, v in resolved.groupby("agent_id")["customer_rating"]
                .mean()
                .sort_index()
                .to_dict()
                .items()
            },
            "dataset_now": str(self.dataset_now),
        }


# Singleton used by the app
_store: TicketStore | None = None


def get_store() -> TicketStore:
    global _store
    if _store is None:
        _store = TicketStore()
    return _store
