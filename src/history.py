"""Optional local demo storage. Only save comparison summaries on explicit request."""
import os
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

DDL = """CREATE TABLE IF NOT EXISTS churn_comparisons (
    id TEXT PRIMARY KEY, saved_utc TEXT NOT NULL, summary TEXT NOT NULL
)"""
INSERT = "INSERT INTO churn_comparisons (id, saved_utc, summary) VALUES (%s, %s, %s)"
RECENT = "SELECT summary FROM churn_comparisons ORDER BY saved_utc DESC, id DESC LIMIT 50"


class HistoryError(Exception):
    pass


def configured():
    return bool(os.environ.get("CHURN_HISTORY_DSN"))


def snapshot(scenario, result):
    return {
        "Saved UTC": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "From": scenario.customer.Contract, "To": scenario.contract,
        "Current bill": scenario.customer.MonthlyCharges,
        "New bill": scenario.monthly_charges,
        "Current %": round(100 * result["current"], 2),
        "Proposed %": round(100 * result["proposed"], 2),
        "Change (pp)": round(result["change_pp"], 2),
        "Threshold %": round(result["threshold"] * 100, 2),
    }


def database(entry=None):
    import json
    dsn = os.environ.get("CHURN_HISTORY_DSN")
    if not dsn:
        raise HistoryError("History is disabled.")
    try:
        import psycopg2
    except ImportError:
        raise HistoryError("PostgreSQL driver missing.") from None
    try:
        with closing(psycopg2.connect(dsn, connect_timeout=3,
                                      options="-c statement_timeout=5000")) as conn:
            with conn, conn.cursor() as cur:
                cur.execute(DDL)
                if entry is not None:
                    cur.execute(INSERT, (str(uuid4()), entry["Saved UTC"], json.dumps(entry)))
                cur.execute(RECENT)
                return [json.loads(row[0]) for row in cur.fetchall()]
    except (psycopg2.Error, ValueError, TypeError):
        raise HistoryError("Cannot access comparison history.") from None
