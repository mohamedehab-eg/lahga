"""Tests for the web demo and the JSON API.

They use the model that is committed in models/lahga.npz, so the last test
also checks that the shipped model still behaves.
"""

import pytest

from app import create_app
from src.normalize import tokenize


@pytest.fixture()
def client():
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "لهجة" in response.get_data(as_text=True)


def test_info_endpoint_describes_the_model(client):
    payload = client.get("/api/info").get_json()
    assert payload["name"] == "Lahga"
    assert set(payload["classes"]) == {"EG", "LB", "LY", "MA", "SD"}
    assert payload["model"]["n_features"] > 1000


def test_predict_returns_a_dialect_with_scores(client):
    response = client.post("/api/predict", json={"text": "انا رايح الشغل دلوقتي وهتأخر شوية"})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["dialect"] in {"EG", "LB", "LY", "MA", "SD"}
    assert 0.0 <= payload["confidence"] <= 1.0
    assert set(payload["scores"]) == {"EG", "LB", "LY", "MA", "SD"}
    assert abs(sum(payload["scores"].values()) - 1.0) < 0.01
    assert isinstance(payload["cue_words"], list)


def test_cue_words_are_real_words_from_the_sentence(client):
    text = "انا رايح الشغل دلوقتي وهتأخر شوية"
    payload = client.post("/api/predict", json={"text": text}).get_json()
    words = set(tokenize(text))
    for cue in payload["cue_words"]:
        assert cue["word"] in words


def test_empty_text_is_rejected(client):
    response = client.post("/api/predict", json={"text": "   "})
    assert response.status_code == 400
    assert response.get_json()["error"] == "empty_text"


def test_too_long_text_is_rejected(client):
    response = client.post("/api/predict", json={"text": "ا" * 1001})
    assert response.status_code == 400
    assert response.get_json()["error"] == "text_too_long"


def test_body_must_be_json(client):
    response = client.post("/api/predict", data="hello")
    assert response.status_code == 400
    assert response.get_json()["error"] == "bad_request"


def test_healthz(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}


def test_unknown_api_route_returns_json(client):
    response = client.get("/api/nope")
    assert response.status_code == 404
    assert response.get_json()["error"] == "not_found"


def test_shipped_model_recognises_an_egyptian_sentence(client):
    payload = client.post(
        "/api/predict", json={"text": "مفيش أحقر من إن حد شبعان يقول لحد جعان اصبر شوية"}
    ).get_json()
    assert payload["dialect"] == "EG"
    assert payload["confidence"] > 0.5
