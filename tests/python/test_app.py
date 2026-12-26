"""Uygulama testleri: sayfa, form ve API uç noktaları."""

import pytest

import app as app_module
from app import SAMPLES, app, fraud_model


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_shows_both_tabs(client):
    response = client.get("/")
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Hazır örnekler" in page
    assert "Kendi değerlerim" in page


@pytest.mark.parametrize("name", SAMPLES)
def test_sample_form_matches_the_real_label(client, name):
    page = client.post("/predict", data={"sample": name}).get_data(as_text=True)
    expected = "fraud" if SAMPLES[name]["is_fraud"] else "normal"
    assert f'class="prediction {expected}"' in page
    assert "Veri setindeki gerçek etiketi" in page


def test_own_values_are_scored_and_kept_in_the_form(client):
    page = client.post("/predict", data=SAMPLES["fraud"]["values"]).get_data(as_text=True)
    assert 'class="prediction fraud"' in page
    assert f'value="{float(SAMPLES["fraud"]["values"]["Amount"])}"' in page


def test_missing_components_show_a_warning(client):
    data = {"Time": "100", "Amount": "49.9", "V1": ""}
    page = client.post("/predict", data=data).get_data(as_text=True)
    assert "V1–V28 alanları boş olduğu için 0 kabul edildi" in page


def test_invalid_form_value_returns_to_the_page_with_an_error(client):
    response = client.post("/predict", data={"Time": "abc"}, follow_redirects=True)
    assert response.status_code == 200
    assert "İşlem verileri geçersiz" in response.get_data(as_text=True)


def test_health_reports_a_ready_model(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True
    assert body["feature_count"] == 30


@pytest.mark.parametrize("name", SAMPLES)
def test_api_classifies_real_transactions(client, name):
    response = client.post("/api/predict", json=SAMPLES[name]["values"])
    body = response.get_json()
    assert response.status_code == 200
    assert body["is_fraud"] is SAMPLES[name]["is_fraud"]
    assert set(body["models"]) == {"logistic_regression", "decision_tree", "random_forest"}


@pytest.mark.parametrize("payload", [{"Amount": "abc"}, {"Amount": None}, [1, 2], "metin"])
def test_api_rejects_invalid_data(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_api_returns_503_without_a_model(client, monkeypatch):
    monkeypatch.setattr(app_module.fraud_model, "pipeline", None)
    assert client.post("/api/predict", json={"Amount": 1}).status_code == 503


def test_form_redirects_without_a_model(client, monkeypatch):
    monkeypatch.setattr(fraud_model, "pipeline", None)
    assert client.post("/predict", data={"Amount": "1"}).status_code == 302
