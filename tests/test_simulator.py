import json
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app, Scenario, simulate
from src import history
from src.predict import ROOT, score

row = json.loads((ROOT / "example.json").read_text())
payload = dict(customer=row, contract="Two year", monthly_charges=79.5)
client = TestClient(app)


def test_simulation():
    result = client.post("/simulate", json=payload).json()
    assert result["current"] == score(row)["probability"]
    assert result["proposed"] == score(dict(row, Contract="Two year"))["probability"]
    assert result["current_review"] and not result["proposed_review"]
    assert result["change_pp"] == pytest.approx(-36.8, abs=.1)
    same = Scenario(**dict(payload, contract=row["Contract"]))
    assert simulate(same)["change_pp"] == 0
    assert simulate(Scenario(**dict(payload, monthly_charges=65.0)))["monthly_change"] == -14.5


@pytest.mark.parametrize("bad", [{"monthly_charges": -1}, {"monthly_charges": 121},
                                 {"contract": "Unknown"}, {"customer": dict(row, tenure=-1)}])
def test_validation(bad):
    assert client.post("/simulate", json=payload | bad).status_code == 422


def test_session(monkeypatch):
    monkeypatch.delenv("CHURN_HISTORY_DSN", raising=False)
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not ui.exception and "session_history" not in ui.session_state
    ui.button(key="save_comparison").click().run()
    ui.selectbox(key="proposal_contract").select("Month-to-month").run()
    assert len(ui.session_state["session_history"]) == 1
    assert next(m.value for m in ui.metric if m.label == "Difference") == "+0.00 pp"
    ui.button(key="save_comparison").click().run()
    latest, previous = ui.session_state["session_history"]
    assert latest["Change (pp)"] == 0 and previous["Change (pp)"] < 0
    assert "PaymentMethod" not in previous and "TotalCharges" not in previous
    assert not ui.exception


def test_database_error(monkeypatch):
    monkeypatch.setenv("CHURN_HISTORY_DSN", "fake")
    with patch("src.history.database", side_effect=history.HistoryError("private")):
        ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        ui.button(key="save_comparison").click().run()
        assert not ui.exception and not ui.success and "private" not in ui.warning[0].value


def test_summary_storage(monkeypatch, tmp_path):
    # Exercise the SQL and transaction path with SQLite's parameter syntax.
    class Cursor(sqlite3.Cursor):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def execute(self, sql, params=()):
            return super().execute(sql.replace("%s", "?"), params)

    class Connection(sqlite3.Connection):
        def cursor(self):
            return super().cursor(factory=Cursor)

    def connect(*args, **kwargs):
        return sqlite3.connect(tmp_path / "demo.db", factory=Connection)

    monkeypatch.setitem(sys.modules, "psycopg2", SimpleNamespace(connect=connect, Error=sqlite3.Error))
    monkeypatch.setenv("CHURN_HISTORY_DSN", "fake")
    scenario = Scenario(**payload)
    item = history.snapshot(scenario, simulate(scenario))
    assert history.database() == []
    assert history.database(item) == [item]
    assert history.database() == [item]
