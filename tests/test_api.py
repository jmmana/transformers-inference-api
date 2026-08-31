import pytest
from fastapi.testclient import TestClient

from transformers_inference_api.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_model_info(client):
    resp = client.get("/model")

    assert resp.status_code == 200
    body = resp.json()
    assert body["generation_model"] == "distilgpt2"
    assert body["generation_params"] > 0


def test_generate_endpoint(client):
    resp = client.post("/generate", json={"prompt": "AI architects", "max_new_tokens": 5})

    assert resp.status_code == 200
    body = resp.json()
    assert body["completion_tokens"] > 0
    assert "AI architects" in body["text"]


def test_embed_endpoint(client):
    resp = client.post("/embed", json={"text": "test sentence"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["dimensions"] == 768
    assert len(body["embedding"]) == 768
