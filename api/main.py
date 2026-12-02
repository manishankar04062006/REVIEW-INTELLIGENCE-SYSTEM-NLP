import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
from src.features.nlp_pipeline import pipeline

app = FastAPI(
    title="Customer Review Intelligence & AI API",
    description="Step-by-step NLP preprocessing, Direct ML Inference, and AI Prediction API",
    version="2.0.0"
)

try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:
    pass

# Live in-memory API telemetry (starts at 0, zero fake/hardcoded numbers)
_api_telemetry = {
    "total_requests": 0,
    "total_predictions": 0,
    "positive_predictions": 0,
    "negative_predictions": 0,
    "neutral_predictions": 0,
    "error_count": 0,
    "latency_history_ms": [],
}


def _record_prediction_telemetry(sentiment: str, elapsed_ms: float):
    _api_telemetry["total_requests"] += 1
    _api_telemetry["total_predictions"] += 1
    if sentiment == "Positive":
        _api_telemetry["positive_predictions"] += 1
    elif sentiment == "Negative":
        _api_telemetry["negative_predictions"] += 1
    else:
        _api_telemetry["neutral_predictions"] += 1
    _api_telemetry["latency_history_ms"].append(round(elapsed_ms, 2))
    if len(_api_telemetry["latency_history_ms"]) > 100:
        _api_telemetry["latency_history_ms"] = _api_telemetry["latency_history_ms"][-100:]


class ReviewRequest(BaseModel):
    review: str
    model: Optional[str] = "best_model"
    ai_provider: Optional[str] = "auto"
    ai_api_key: Optional[str] = None


class BulkReviewRequest(BaseModel):
    reviews: List[str]
    model: Optional[str] = "best_model"
    ai_provider: Optional[str] = "auto"
    ai_api_key: Optional[str] = None


class AIChatRequest(BaseModel):
    review: str
    question: str
    ai_provider: Optional[str] = "auto"
    ai_api_key: Optional[str] = None


@app.get("/")
def home():
    _api_telemetry["total_requests"] += 1
    return {
        "message": "Customer Review Intelligence API is running",
        "nlp_techniques": [
            "NLTK: Tokenization, stop-word removal, and stemming",
            "spaCy: Lemmatization and POS analysis",
            "Scikit-learn: TF-IDF feature extraction",
            "Machine Learning: Direct Supervised Classification (Live Inference)",
            "Rule & Lexicon: Aspect-based sentiment analysis",
            "AI Review Intelligence API: Gemini / OpenAI / Valence-Discourse AI prediction & insights"
        ],
        "available_models": list(pipeline.get_available_models().keys()),
        "endpoints": ["/analyze", "/ai/predict", "/nlp/pipeline", "/predict/bulk", "/models", "/health", "/metrics/summary"]
    }


@app.get("/models")
def get_models():
    """Returns available direct machine learning models for prediction"""
    _api_telemetry["total_requests"] += 1
    return {
        "models": pipeline.get_available_models()
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.get("/metrics/summary")
def metrics_summary():
    """Returns live API telemetry metrics without hardcoded defaults."""
    latencies = _api_telemetry["latency_history_ms"]
    avg_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p95_ms = round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0
    total_req = max(1, _api_telemetry["total_requests"])
    err_rate = round((_api_telemetry["error_count"] / total_req) * 100, 2) if _api_telemetry["total_requests"] > 0 else 0.0
    return {
        "total_requests": _api_telemetry["total_requests"],
        "total_predictions": _api_telemetry["total_predictions"],
        "positive_predictions": _api_telemetry["positive_predictions"],
        "negative_predictions": _api_telemetry["negative_predictions"],
        "neutral_predictions": _api_telemetry["neutral_predictions"],
        "error_count": _api_telemetry["error_count"],
        "error_rate_pct": err_rate,
        "avg_latency_ms": avg_ms,
        "p95_latency_ms": p95_ms,
        "latency_history_ms": latencies[-30:],
    }


@app.post("/analyze")
def analyze(request: ReviewRequest):
    t0 = time.perf_counter()
    model_name = request.model or "best_model"
    analysis = pipeline.full_nlp_analysis(
        request.review,
        model_name=model_name,
        ai_provider=request.ai_provider or "auto",
        api_key=request.ai_api_key,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    _record_prediction_telemetry(analysis["combined_consensus"]["final_sentiment"], elapsed_ms)

    return {
        "review": request.review,
        "direct_model": analysis["direct_model"],
        "all_models": analysis["all_models"],
        "ai_prediction": analysis["ai_prediction"],
        "combined_consensus": analysis["combined_consensus"],
        "overall_sentiment": analysis["ml_sentiment"]["sentiment"],
        "sentiment_score": analysis["ml_sentiment"]["score"],
        "confidence": analysis["ml_sentiment"].get("confidence"),
        "aspects": [
            {
                "aspect": item["aspect"],
                "sentiment": item["sentiment"],
                "sentence": item["sentence"]
            }
            for item in analysis["aspects"]
        ],
        "latency_ms": round(elapsed_ms, 2),
    }


@app.post("/ai/predict")
def ai_predict_endpoint(request: ReviewRequest):
    """
    Dedicated AI Prediction & Step-by-Step Analysis API endpoint.
    Returns AI prediction, AI executive output, ML model predictions, step-by-step NLP pipeline,
    and aspect extraction for a single review.
    """
    t0 = time.perf_counter()
    model_name = request.model or "best_model"
    analysis = pipeline.full_nlp_analysis(
        request.review,
        model_name=model_name,
        ai_provider=request.ai_provider or "auto",
        api_key=request.ai_api_key,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    _record_prediction_telemetry(analysis["ai_prediction"]["sentiment"], elapsed_ms)

    return {
        "review": request.review,
        "ai_prediction": analysis["ai_prediction"],
        "direct_model": analysis["direct_model"],
        "all_models": analysis["all_models"],
        "combined_consensus": analysis["combined_consensus"],
        "aspects": analysis["aspects"],
        "text_stats": analysis["text_stats"],
        "cleaned_text": analysis["cleaned_text"],
        "sentences": analysis["sentences"],
        "tokens": analysis["tokens"],
        "filtered_tokens": analysis["filtered_tokens"],
        "stemmed_tokens": analysis["stemmed_tokens"],
        "lemmatized_tokens": analysis["lemmatized_tokens"],
        "tfidf_features": analysis["tfidf_features"],
        "latency_ms": round(elapsed_ms, 2),
    }


@app.post("/nlp/pipeline")
def nlp_pipeline_endpoint(request: ReviewRequest):
    """
    Returns step-by-step results of all NLP techniques, direct model inference, and AI prediction
    """
    t0 = time.perf_counter()
    model_name = request.model or "best_model"
    res = pipeline.full_nlp_analysis(
        request.review,
        model_name=model_name,
        ai_provider=request.ai_provider or "auto",
        api_key=request.ai_api_key,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    _record_prediction_telemetry(res["combined_consensus"]["final_sentiment"], elapsed_ms)
    return res


@app.post("/predict/bulk")
def bulk_predict_endpoint(request: BulkReviewRequest):
    """Batch prediction endpoint for multiple reviews using ML + AI predictions."""
    t0 = time.perf_counter()
    model_name = request.model or "best_model"
    clean_reviews = [str(rev).strip() for rev in request.reviews if str(rev).strip()]
    ml_batch = pipeline.predict_batch_direct_model(clean_reviews, model_name=model_name)
    from src.features.ai_predictor import ai_predictor

    # Use local fast AI agent when batch is > 15 to avoid external rate limits/timeouts
    effective_provider = request.ai_provider or "auto"
    if len(clean_reviews) > 15 and effective_provider == "auto":
        effective_provider = "local"

    results = []
    pos_c, neg_c, neu_c = 0, 0, 0
    for idx, (text, ml_res) in enumerate(zip(clean_reviews, ml_batch), start=1):
        ai_res = ai_predictor.analyze_review_ai(
            text,
            ai_provider=effective_provider,
            api_key=request.ai_api_key,
        )
        final_sent = ml_res["sentiment"]
        if final_sent == "Positive":
            pos_c += 1
        elif final_sent == "Negative":
            neg_c += 1
        else:
            neu_c += 1
        results.append({
            "index": idx,
            "review": text,
            "ml_sentiment": ml_res["sentiment"],
            "ml_confidence": ml_res["confidence"],
            "ai_sentiment": ai_res["sentiment"],
            "ai_confidence": ai_res["confidence"],
            "ai_polarity_score": ai_res["polarity_score"],
            "ai_summary": ai_res["summary"],
            "key_strengths": ai_res.get("key_strengths", []),
            "key_issues": ai_res.get("key_issues", []),
            "suggestions": ai_res.get("suggestions", []),
        })
    elapsed_ms = (time.perf_counter() - t0) * 1000
    total = len(results)
    _api_telemetry["total_requests"] += 1
    _api_telemetry["total_predictions"] += total
    _api_telemetry["positive_predictions"] += pos_c
    _api_telemetry["negative_predictions"] += neg_c
    _api_telemetry["neutral_predictions"] += neu_c

    return {
        "total_predictions": total,
        "positive": pos_c,
        "negative": neg_c,
        "neutral": neu_c,
        "results": results,
        "latency_ms": round(elapsed_ms, 2),
    }


@app.post("/ai/chat")
def ai_chat_endpoint(request: AIChatRequest):
    """Interactive AI Agent Q&A endpoint for a customer review."""
    from src.features.ai_predictor import ask_ai_agent
    _api_telemetry["total_requests"] += 1
    return ask_ai_agent(
        review_text=request.review,
        question=request.question,
        ai_provider=request.ai_provider or "auto",
        api_key=request.ai_api_key,
    )
