import json
import math
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from src.predict import ROOT, score
from src.preprocessing import CAT, NUM, load
from src.retention import draft, explain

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


def test_local_draft():
    answer = "How has setup gone so far?"
    with patch("src.retention.httpx.post") as post:
        post.return_value.json.return_value = {"response": answer}
        assert draft(explain(sample)["actions"]) == answer
        payload = post.call_args.kwargs["json"]
        assert "79.5" not in payload["prompt"]
        post.return_value.json.return_value = {"response": " "}
        with pytest.raises(ValueError):
            draft(["Ask about setup."])


def test_offline_review():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    with patch("src.retention.httpx.post", side_effect=httpx.ConnectTimeout("offline")):
        ui.button[0].click().run()
    assert not ui.exception
    assert any("unavailable" in item.value for item in ui.info)
    ui.selectbox[0].select("Two year").run()
    assert not ui.exception
    assert all("Qwen" not in button.label for button in ui.button)
