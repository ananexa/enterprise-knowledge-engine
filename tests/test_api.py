from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "fast_model" in data
    assert "reasoning_model" in data


def test_query_calculator_route():
    payload = {
        "query": "Calculate (125 * 4) + 50",
        "session_id": "test-session-calc",
    }
    response = client.post("/api/v1/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "550" in data["answer"]
    assert data["total_latency_ms"] > 0


def test_traces_endpoint():
    response = client.get("/api/v1/traces?limit=5")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
