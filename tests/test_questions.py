
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "running" in response.json()["message"]


def test_machine_learning_question():
    response = client.post(
        "/ask",
        json={"question": "What is machine learning?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "What is machine learning?"
    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0


def test_calculation_question():
    response = client.post(
        "/ask",
        json={"question": "What is 25 * 4?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["calculation"]["success"] is True
    assert data["calculation"]["result"] == 100
    assert data["sources"] == []


def test_empty_question():
    response = client.post(
        "/ask",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_missing_question():
    response = client.post("/ask", json={})

    assert response.status_code == 422


def test_invalid_request_type():
    response = client.post(
        "/ask",
        json={"question": 12345},
    )

    assert response.status_code == 422


def test_question_length_limit():
    response = client.post(
        "/ask",
        json={"question": "A" * 2001},
    )

    assert response.status_code == 422
