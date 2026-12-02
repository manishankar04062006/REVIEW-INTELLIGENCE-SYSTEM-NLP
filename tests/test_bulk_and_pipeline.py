from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from src.features.nlp_pipeline import pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_ensemble_batch_matches_single_predictions():
    reviews = [
        "Excellent quality and great value for money!",
        "Terrible battery life and keeps disconnecting.",
        "It arrived on time, works as expected.",
    ]
    batch_res = pipeline.predict_batch_direct_model(reviews, model_name="ensemble")
    assert len(batch_res) == len(reviews)

    for text, b_item in zip(reviews, batch_res):
        s_item = pipeline.predict_direct_model(text, model_name="ensemble")
        assert b_item["sentiment"] == s_item["sentiment"]
        assert b_item["score"] == s_item["score"]
        assert b_item["confidence"] == s_item["confidence"]
        assert b_item["probabilities"] == s_item["probabilities"]
        assert b_item["ensemble_votes"] == s_item["ensemble_votes"]


def test_bulk_predict_ensemble_endpoint():
    resp = client.post(
        "/predict/bulk",
        json={
            "reviews": [
                "Great sound quality!",
                "Poor packaging and broken item.",
            ],
            "model": "ensemble",
            "ai_provider": "local",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_predictions"] == 2
    assert len(data["results"]) == 2


def test_dashboard_detect_review_column_and_bulk_render():
    at = AppTest.from_file(PROJECT_ROOT / "dashboard" / "app.py", default_timeout=60)
    at.run()
    assert not at.exception

    from dashboard.app import detect_review_column, run_bulk_reviews_prediction

    df = pd.DataFrame({
        "id": [1, 2, 3],
        "rating": [5, 1, 3],
        "customer_notes": [
            "Amazing headphones with clear audio!",
            "Battery drains way too fast and feels cheap.",
            "Decent product for the price.",
        ],
    })
    assert detect_review_column(df) == "customer_notes"

    # Exercise local batch path (> 300 rows) to verify performance and zero errors
    bulk_res = run_bulk_reviews_prediction(
        df["customer_notes"].tolist() * 110,
        model_name="ensemble",
        filename="sample.csv",
    )
    assert bulk_res is not None
    assert bulk_res["total"] == 330

    at.session_state["bulk_analysis"] = bulk_res
    at.run()
    assert not at.exception
    assert any("Bulk Review Prediction & Data Analysis" in md.value for md in at.markdown)

    # Verify Page 2 (Bulk Prediction) also renders bulk results cleanly
    at.radio[0].set_value("Bulk Prediction").run()
    assert not at.exception
    assert any("Bulk Review Prediction & Data Analysis" in md.value for md in at.markdown)
