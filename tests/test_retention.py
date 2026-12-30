import json
import math

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from src.predict import ROOT, score
from src.preprocessing import CAT, NUM, load
from src.retention import explain

sample = json.loads((ROOT / "example.json").read_text())


def test_explanations_reproduce_scores():
    for row in load()[NUM + CAT].to_dict("records"):
        result = explain(row)
        values = result["shap_log_odds"]
        assert set(values) == set(NUM + CAT)
        logit = result["base_log_odds"] + sum(values.values())
        assert 1 / (1 + math.exp(-logit)) == pytest.approx(score(row)["probability"], abs=1e-12)


def test_explain_api():
    client = TestClient(app)
    result = client.post("/explain", json=sample).json()
    assert result["review"] and len(result["actions"]) == 3
    assert result["shap_log_odds"]["tenure"] > 0
    assert client.post("/explain", json=dict(sample, tenure=-1)).status_code == 422
    low = explain(dict(sample, Contract="Two year"))
    assert not low["review"] and "routine" in low["actions"][0]


def test_review_guidance():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not ui.exception
    assert any("setup" in m.value for m in ui.markdown)
    ui.selectbox[0].select("Two year").run()
    assert not ui.exception
    assert any("routine service" in m.value for m in ui.markdown)
