"""Smoke tests.  Run: python -m pytest"""
import io
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_predict():
    r = client.post("/predict", json={"TotalVisits": 5, "Lead Source": "Reference"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["conversion_probability"] <= 1
    assert body["tier"] in {"Hot", "Warm", "Cold"}
    assert len(body["top_reasons"]) == 3


def test_predict_rejects_bad_input():
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"TotalVisits": -1}).status_code == 422


def test_batch_is_ranked():
    with open(ROOT / "data" / "sample_leads.csv", "rb") as f:
        r = client.post("/predict-batch", files={"file": ("leads.csv", f)})
    assert r.status_code == 200
    assert pd.read_csv(io.StringIO(r.text))["Conversion Probability"].is_monotonic_decreasing


def test_batch_rejects_wrong_file():
    r = client.post("/predict-batch", files={"file": ("x.csv", b"a,b\n1,2\n")})
    assert r.status_code == 400


def test_ui_scores_a_lead():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Conversion probability" for m in at.metric)
