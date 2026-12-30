import json
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from api.batch import rank_csv
from api.main import Scenario, simulate
from src.impact import impact, compare, profile
from src.predict import ROOT
from src import history

row = json.loads((ROOT / "example.json").read_text())


def test_roi():
    data = pd.DataFrame({"Probability": [.5, .25], "Monthly charges": [60, 40]})
    result = impact(data, .25, 4, .5, 5)
    assert result == dict(saved=.1875, spend=10, revenue=40, net=10, roi=1, break_even=.125)
    assert impact(data, 0, 1, 0, 0)["roi"] is None
    assert impact(data, 1, 1, 0, 10)["break_even"] is None
    with pytest.raises(ValueError):
        impact(data, 1.1, 1, .5, 1)


def test_drift():
    def sample(contract):
        raw = pd.DataFrame([dict(row, Contract=contract)] * 120).to_csv(index=False).encode()
        return profile(rank_csv(raw, include_features=True))

    first = sample("One year")
    assert compare(first, first).Distance.max() == 0
    second = sample("Two year")
    distances = compare(first, second).set_index("Field")
    assert len(distances) == 10
    assert distances.loc["Contract", "Distance"] == 1
    assert distances.loc["tenure", "Distance"] == 0
    reference = json.loads((ROOT / "reports/reference.json").read_text())
    assert all(sum(v.values()) == pytest.approx(1) for v in reference["distributions"].values())
    assert compare(first, reference).Distance.between(0, 1.00000001).all()


def test_campaign_ui():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not ui.exception
    assert any("Drift alerts are paused" in item.value for item in ui.info)
    ui.slider(key="prevented").set_value(0).run()
    assert not ui.exception
    assert next(m.value for m in ui.metric if m.label == "Return on spend") == "-100.0%"


@pytest.mark.skipif(not os.getenv("CI_POSTGRES_DSN"), reason="Requires disposable PostgreSQL")
def test_postgres_roundtrip(monkeypatch):
    monkeypatch.setenv("CHURN_HISTORY_DSN", os.environ["CI_POSTGRES_DSN"])
    scenario = Scenario(customer=row, contract="Two year", monthly_charges=65.)
    item = history.snapshot(scenario, simulate(scenario))
    assert history.database(item)[0] == item
    assert history.database()[0] == item
