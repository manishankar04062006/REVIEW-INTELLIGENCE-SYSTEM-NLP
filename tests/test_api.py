from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["message"]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_endpoint():
    response = client.post(
        "/analyze",
        json={
            "review": "The headphones have clear sound but keep disconnecting."
        }
    )

    assert response.status_code == 200

    data = response.json()
    assert any(
        item["aspect"] == "sound" and item["sentiment"] == "Positive"
        for item in data["aspects"]
    )
    assert any(
        item["aspect"] == "connectivity" and item["sentiment"] == "Negative"
        for item in data["aspects"]
    )


def test_invalid_request():
    response = client.post("/analyze", json={})
    assert response.status_code == 422


def test_nlp_pipeline_endpoint():
    response = client.post(
        "/nlp/pipeline",
        json={
            "review": "The headphones have clear sound but keep disconnecting."
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "tokens" in data
    assert "stemmed_tokens" in data
    assert "lemmatized_tokens" in data
    assert "ml_sentiment" in data
    assert "aspects" in data


def test_models_endpoint():
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "logistic_regression" in data["models"]
    assert "linear_svc" in data["models"]
    assert "multinomial_nb" in data["models"]
    assert "ensemble" in data["models"]


def test_direct_model_and_ai_prediction():
    response = client.post(
        "/analyze",
        json={
            "review": "The headphones have clear sound but keep disconnecting.",
            "model": "logistic_regression"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "direct_model" in data
    assert data["direct_model"]["model_key"] == "logistic_regression"
    assert "sentiment" in data["direct_model"]
    assert "confidence" in data["direct_model"]
    assert "ai_prediction" in data
    assert "summary" in data["ai_prediction"]
    assert "reasoning" in data["ai_prediction"]
    assert "actionable_recommendation" in data["ai_prediction"]
    assert "combined_consensus" in data


def test_ai_predict_endpoint():
    response = client.post(
        "/ai/predict",
        json={
            "review": "The battery lasts all day and sound is crisp, but the headband feels tight.",
            "model": "best_model",
            "ai_provider": "local"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "ai_prediction" in data
    ai = data["ai_prediction"]
    assert ai["sentiment"] in ("Positive", "Negative", "Neutral")
    assert "probabilities" in ai
    assert "clause_scores" in ai and len(ai["clause_scores"]) >= 2
    assert "all_models" in data and len(data["all_models"]) == 4
    assert "text_stats" in data and data["text_stats"]["word_count"] > 0
    assert "tokens" in data
    assert "lemmatized_tokens" in data


def test_bulk_predict_and_metrics_summary():
    bulk_resp = client.post(
        "/predict/bulk",
        json={
            "reviews": [
                "Great build quality and fast shipping!",
                "Stopped working after two days."
            ],
            "ai_provider": "local"
        }
    )
    assert bulk_resp.status_code == 200
    b_data = bulk_resp.json()
    assert b_data["total_predictions"] == 2
    assert len(b_data["results"]) == 2

    metrics_resp = client.get("/metrics/summary")
    assert metrics_resp.status_code == 200
    m_data = metrics_resp.json()
    assert m_data["total_predictions"] >= 2


def test_ai_chat_endpoint():
    chat_resp = client.post(
        "/ai/chat",
        json={
            "review": "Sound is crisp but bluetooth keeps disconnecting.",
            "question": "What should we fix?",
            "ai_provider": "local"
        }
    )
    assert chat_resp.status_code == 200
    c_data = chat_resp.json()
    assert "answer" in c_data and len(c_data["answer"]) > 0
    assert "engine" in c_data
