from fastapi.testclient import TestClient
from ner_news.api import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_ready"] is True

def test_predict_success():
    response = client.post("/predict", json={"text": "Сергей Лавров встретился с ООН в Москве."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_version"]
    assert isinstance(payload["entities"], list)
    for entity in payload["entities"]:
        assert entity["start"] >= 0
        assert entity["end"] > entity["start"]
        assert entity["text"]

def test_predict_empty_text():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422

def test_predict_missing_field():
    response = client.post("/predict", json={})
    assert response.status_code == 422

def test_docs_available():
    assert client.get("/docs").status_code == 200
