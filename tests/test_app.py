import json
import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.predict import ROOT
from src.preprocessing import load
from streamlit.testing.v1 import AppTest

client = TestClient(app)
row = json.loads((ROOT / "example.json").read_text())


def test_data():
    df = load()
    assert len(df) == df.customerID.nunique() == 7043
    assert df.TotalCharges.ge(0).all()


def test_prediction():
    assert client.get("/health").json()["ready"]
    result = client.post("/predict", json=row).json()
    assert 0 < result["probability"] < 1
    assert result["review"] == (result["probability"] >= result["threshold"])


@pytest.mark.parametrize("bad", [{"tenure": -1}, {"Contract": "unknown"}, {"Churn":"Yes"},
                                 {"InternetService":"No"}, {"MonthlyCharges": -10}])
def test_invalid(bad):
    assert client.post("/predict", json=row | bad).status_code == 422


def test_dashboard():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not ui.exception
    assert ui.metric[0].value == f"{client.post('/predict', json=row).json()['probability']:.1%}"
    ui.selectbox[1].select("No").run()
    assert not ui.exception
