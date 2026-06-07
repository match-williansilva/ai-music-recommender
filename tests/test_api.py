from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_check_should_return_healthy_status():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_recommendations_should_return_success():
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == 1
    assert "recommendations" in data
    assert len(data["recommendations"]) > 0


def test_recommendations_should_respect_top_n():
    response = client.get("/recommendations/1?top_n=2")

    assert response.status_code == 200

    data = response.json()

    assert len(data["recommendations"]) <= 2


def test_recommendations_should_return_404_for_invalid_user():
    response = client.get("/recommendations/999")

    assert response.status_code == 404