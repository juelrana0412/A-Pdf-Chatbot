
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


# -------------------------
# Home Endpoint
# -------------------------

def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "running" in response.json()["message"]


# -------------------------
# Text-Based Questions
# -------------------------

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


def test_supervised_learning_question():
    response = client.post(
        "/ask",
        json={
            "question": "What is the difference between supervised and unsupervised learning?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0


# -------------------------
# Calculation Questions
# -------------------------

def test_basic_calculation():
    response = client.post(
        "/ask",
        json={"question": "What is 25 * 4?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["calculation"]["success"] is True
    assert data["calculation"]["result"] == 100
    assert data["sources"] == []


def test_calculation_with_operator_precedence():
    response = client.post(
        "/ask",
        json={"question": "Calculate 40 + 2.1 * 70"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["calculation"]["success"] is True
    assert data["calculation"]["result"] == 187.0
    assert data["sources"] == []


# -------------------------
# Figure-Based Questions
# -------------------------

def test_polynomial_regression_figure():
    response = client.post(
        "/ask",
        json={
            "question": (
                "Explain Figure 3.3.1. "
                "Which polynomial regression model represents "
                "underfitting, good fitting, and overfitting?"
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["answer"]) > 0


def test_loan_decision_tree_figure():
    response = client.post(
        "/ask",
        json={
            "question": (
                "In Figure 7.1.1, if income is above 40k "
                "and debt ratio is 0.5, will the loan be approved?"
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["answer"]) > 0


# -------------------------
# Table-Based Questions
# -------------------------

def test_knn_naive_bayes_table():
    response = client.post(
        "/ask",
        json={
            "question": (
                "What are the main differences between "
                "k-NN and Naive Bayes in Table 6.2.1?"
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["answer"]) > 0


def test_algorithm_guide_table():
    response = client.post(
        "/ask",
        json={
            "question": (
                "What does Table A.1.1 explain about "
                "the practical characteristics of machine learning algorithms?"
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["answer"]) > 0


# -------------------------
# Request Validation
# -------------------------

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
