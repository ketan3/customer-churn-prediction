import json
from unittest.mock import patch

import httpx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.assistant import (LOCAL, CLOUD, MODES, account_notes, answer, generate,
                           summary, cloud_ready)
from src.predict import ROOT
from src.retention import explain

sample = json.loads((ROOT / "example.json").read_text())
batch = pd.DataFrame({"Record": [2, 1, 3], "Probability": [.8, .6, .1],
                      "Review": [True, True, False], "Monthly charges": [10., 30., 60.],
                      "Contract": ["One year", "Two year", "Two year"]})


def test_customer_notes():
    notes = account_notes(sample, explain(sample))
    assert "72.1%" in notes[MODES[0]] and "lowers" in notes[MODES[0]]
    assert "setup" in notes[MODES[1]]
    for mode in MODES[2:4]:
        assert "setup" in notes[mode] and "%" not in notes[mode]
    low = dict(sample, Contract="Two year")
    assert "routine" in account_notes(low, explain(low))[MODES[1]]


def test_questions():
    assert "40.00" in summary(batch)
    assert "1 of 2" in answer(batch, "Who should I prioritize with ₹50,000?", 0, 30000)
    assert "0 of 2" in answer(batch, "contact first", 0, 10)
    assert "2 of 2" in answer(batch, "budget", 0, 0)
    assert "1 of 2" in answer(batch, "top 1", 100, 10)
    assert "35.0%" in answer(batch, "compare contracts", 0, 0)
    assert "Record 2" in answer(batch, "highest risk", 0, 0)
    assert answer(batch, "predict our profit next year", 0, 0) is None


def test_generation(monkeypatch):
    monkeypatch.delenv("RETENTION_CHAT_KEY", raising=False)
    assert not cloud_ready()
    with patch("src.assistant.httpx.post") as post:
        with pytest.raises(ValueError):
            generate(MODES[0], "example", CLOUD)
        post.assert_not_called()
        post.return_value.json.return_value = {"response": "Draft"}
        assert generate(MODES[0], "example", LOCAL) == "Draft"
        assert post.call_args.kwargs["json"]["think"] is False
        for data in [{"response": " "}, {"response": "partial", "done_reason": "length"}, {}]:
            post.return_value.json.return_value = data
            with pytest.raises(ValueError):
                generate(MODES[0], "example", LOCAL)
        monkeypatch.setenv("RETENTION_CHAT_KEY", "testing")
        monkeypatch.setenv("RETENTION_CHAT_URL", "https://example.invalid/chat/completions")
        monkeypatch.setenv("RETENTION_CHAT_MODEL", "mock")
        post.return_value.json.return_value = {"choices": [{"message": {"content": "Cloud draft"}}]}
        assert generate(MODES[4], summary(batch), CLOUD) == "Cloud draft"
        assert "testing" not in str(post.call_args.kwargs["json"])


def test_ui():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    for mode in MODES:
        ui.selectbox(key="assistant_mode").select(mode).run()
        assert not ui.exception
    ui.text_input(key="batch_question_text").set_value("Who should I contact first?")
    next(b for b in ui.button if b.label == "Ask").click().run()
    assert ui.session_state["chat_log"][-1][1].startswith("With")
    ui.selectbox(key="assistant_provider").select(LOCAL).run()
    with patch("src.assistant_ui.generate", side_effect=httpx.ConnectTimeout("offline")):
        ui.button(key="write_assistant").click().run()
        assert any("offline result" in w.value for w in ui.warning)
    with patch("src.assistant_ui.generate", return_value="Example draft"):
        ui.button(key="write_assistant").click().run()
        assert any(t.value == "Example draft" for t in ui.text)
    ui.number_input(key="chat_budget").set_value(1.).run()
    assert not ui.session_state["chat_log"]
    assert all(t.value != "Example draft" for t in ui.text)
