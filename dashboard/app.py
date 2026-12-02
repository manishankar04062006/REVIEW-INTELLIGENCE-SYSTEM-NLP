"""
Review Prediction & AI Intelligence System
File: dashboard/app.py
Clean Input -> Prediction -> AI Agent Output -> 4 Best Graphs workflow
with automatic Single Review & Bulk CSV Data Analysis sections.
Zero default reviews, zero dummy numbers, high-contrast light theme.
"""

import os
import re
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features.nlp_pipeline import (
    predict_direct_model,
    predict_batch_direct_model,
    full_nlp_analysis,
    AVAILABLE_MODELS,
)
from src.features.ai_predictor import generate_ai_review_insights, ask_ai_agent

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://127.0.0.1:5000")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://127.0.0.1:9090")
PROMETHEUS_INTERNAL_URL = os.getenv("PROMETHEUS_INTERNAL_URL", PROMETHEUS_URL)
GRAFANA_URL = os.getenv("GRAFANA_URL", "http://127.0.0.1:3000")
GRAFANA_INTERNAL_URL = os.getenv("GRAFANA_INTERNAL_URL", GRAFANA_URL)
_API_CONNECT_TIMEOUT = 0.5
_MAX_TABLE_PREVIEW_ROWS = 1000
_MAX_TREND_POINTS = 400

st.set_page_config(
    page_title="Review Prediction & AI System",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Session State (Starts Clean at 0 Predictions, Empty Review Input)
# -----------------------------------------------------------------------------
if "current_page" not in st.session_state:
    st.session_state.current_page = "Input & Prediction"

if "review_input" not in st.session_state:
    st.session_state.review_input = ""

if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None

if "bulk_analysis" not in st.session_state:
    st.session_state.bulk_analysis = None

if "last_bulk_signature" not in st.session_state:
    st.session_state.last_bulk_signature = None

if "agent_chat_history" not in st.session_state:
    st.session_state.agent_chat_history = []

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "stats" not in st.session_state:
    st.session_state.stats = {
        "total": 0,
        "positive": 0,
        "negative": 0,
        "neutral": 0,
        "pos_pct": 0.0,
        "neg_pct": 0.0,
        "neu_pct": 0.0,
    }


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def recompute_stats_from_history():
    history = st.session_state.prediction_history
    total = len(history)
    pos = neg = neu = 0
    for r in history:
        sent = r.get("Final Prediction")
        if sent == "Positive":
            pos += 1
        elif sent == "Negative":
            neg += 1
        else:
            neu += 1
    denom = max(1, total)
    st.session_state.stats = {
        "total": total,
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "pos_pct": round((pos / denom) * 100, 1) if total > 0 else 0.0,
        "neg_pct": round((neg / denom) * 100, 1) if total > 0 else 0.0,
        "neu_pct": round((neu / denom) * 100, 1) if total > 0 else 0.0,
    }


def _build_history_entry(
    analysis: Dict[str, Any],
    idx: int,
    source: str = "Single Review",
    timestamp_str: Optional[str] = None,
) -> Dict[str, Any]:
    dm = analysis.get("direct_model", {})
    ai = analysis.get("ai_prediction", {})
    cons = analysis.get("combined_consensus", {})
    review_txt = analysis.get("review", "")
    ml_conf_pct = round(float(dm.get("confidence", 0.5)) * 100, 1)
    ai_conf_pct = round(float(ai.get("confidence", 0.5)) * 100, 1)

    return {
        "#": idx,
        "Time": timestamp_str or datetime.now().strftime("%H:%M:%S"),
        "Source": source,
        "Review": review_txt[:100] + ("..." if len(review_txt) > 100 else ""),
        "ML Prediction": dm.get("sentiment", "Neutral"),
        "ML Confidence": f"{ml_conf_pct}%",
        "AI Prediction": ai.get("sentiment", "Neutral"),
        "AI Confidence": f"{ai_conf_pct}%",
        "Polarity": round(float(ai.get("polarity_score", 0.0)), 3),
        "Final Prediction": cons.get("final_sentiment", ai.get("sentiment", "Neutral")),
        "AI Engine": ai.get("engine", "AI Agent"),
        "_ml_conf_num": ml_conf_pct,
        "_ai_conf_num": ai_conf_pct,
    }


def record_prediction(analysis: Dict[str, Any], source: str = "Single Review"):
    idx = len(st.session_state.prediction_history) + 1
    st.session_state.prediction_history.append(
        _build_history_entry(analysis, idx=idx, source=source)
    )
    recompute_stats_from_history()


def record_bulk_predictions(analyses: List[Dict[str, Any]], source: str = "Bulk CSV"):
    if not analyses:
        return
    base_idx = len(st.session_state.prediction_history) + 1
    ts = datetime.now().strftime("%H:%M:%S")
    entries = [
        _build_history_entry(item, idx=base_idx + offset, source=source, timestamp_str=ts)
        for offset, item in enumerate(analyses)
    ]
    st.session_state.prediction_history.extend(entries)
    recompute_stats_from_history()


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Safely read an uploaded CSV across common encodings."""
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=enc)
        except UnicodeDecodeError:
            continue
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, encoding="latin-1", on_bad_lines="skip")


def detect_review_column(df: pd.DataFrame) -> str:
    """Automatically detect the best review text column in an uploaded dataframe."""
    preferred = [
        "review", "reviews", "review_text", "comment", "comments",
        "text", "feedback", "cleaned_comments", "message", "description"
    ]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]

    # Otherwise choose the text/string column with longest average string length
    text_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and (pd.api.types.is_string_dtype(df[c]) or df[c].dtype == "object")
    ]
    if text_cols:
        best_col = max(
            text_cols,
            key=lambda c: df[c].dropna().astype(str).str.len().mean() if not df[c].dropna().empty else 0,
        )
        return best_col
    return df.columns[0]


def run_single_review_prediction(review_text: str, model_name: str = "best_model") -> Dict[str, Any]:
    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{API_URL}/ai/predict",
            json={"review": review_text, "model": model_name, "ai_provider": "auto"},
            timeout=(_API_CONNECT_TIMEOUT, 15),
        )
        if resp.status_code == 200:
            data = resp.json()
            data["_served_via"] = f"FastAPI AI Endpoint • {round((time.perf_counter() - t0) * 1000, 1)} ms"
            return data
    except Exception:
        pass

    t0 = time.perf_counter()
    data = full_nlp_analysis(review_text, model_name=model_name, ai_provider="auto")
    data["_served_via"] = f"Direct Local Engine • {round((time.perf_counter() - t0) * 1000, 1)} ms"
    return data


def run_bulk_reviews_prediction(
    reviews: List[str],
    model_name: str = "best_model",
    filename: str = "uploaded.csv",
    progress_bar=None,
) -> Optional[Dict[str, Any]]:
    """Run fast vectorized ML + AI predictions on a batch of reviews."""
    clean_reviews = [str(r).strip() for r in reviews if pd.notna(r) and str(r).strip()]
    if not clean_reviews:
        return None

    rows = []
    history_batch: List[Dict[str, Any]] = []
    strengths_pool: List[str] = []
    issues_pool: List[str] = []
    suggestions_pool: List[str] = []
    seen_strengths = set()
    seen_issues = set()
    seen_suggestions = set()
    served_via = "Direct Local Batch Engine"

    def _collect_highlights(item_dict: Dict[str, Any]):
        if len(strengths_pool) < 4:
            for s in item_dict.get("key_strengths", []):
                if "No prominent" not in s and s not in seen_strengths:
                    seen_strengths.add(s)
                    strengths_pool.append(s)
                    if len(strengths_pool) >= 4:
                        break
        if len(issues_pool) < 4:
            for iss in item_dict.get("key_issues", []):
                if "No major issues" not in iss and iss not in seen_issues:
                    seen_issues.add(iss)
                    issues_pool.append(iss)
                    if len(issues_pool) >= 4:
                        break
        if len(suggestions_pool) < 4:
            for sug in item_dict.get("suggestions", []):
                if sug not in seen_suggestions:
                    seen_suggestions.add(sug)
                    suggestions_pool.append(sug)
                    if len(suggestions_pool) >= 4:
                        break

    used_api = False
    if len(clean_reviews) <= 300:
        try:
            t0 = time.perf_counter()
            resp = requests.post(
                f"{API_URL}/predict/bulk",
                json={"reviews": clean_reviews, "model": model_name, "ai_provider": "local"},
                timeout=(_API_CONNECT_TIMEOUT, 20),
            )
            if resp.status_code == 200:
                bdata = resp.json()
                if bdata.get("results"):
                    served_via = f"FastAPI Bulk AI Endpoint • {round((time.perf_counter() - t0) * 1000, 1)} ms"
                    used_api = True
                    for item in bdata["results"]:
                        ml_sent = item.get("ml_sentiment", "Neutral")
                        ml_conf = float(item.get("ml_confidence", 0.5))
                        ai_sent = item.get("ai_sentiment", "Neutral")
                        ai_conf = float(item.get("ai_confidence", 0.5))
                        ai_pol = float(item.get("ai_polarity_score", 0.0))
                        is_agr = ml_sent == ai_sent
                        cons_sent = ml_sent if is_agr else (ai_sent if ai_conf >= ml_conf else ml_sent)

                        _collect_highlights(item)

                        rec = {
                            "#": item.get("index", len(rows) + 1),
                            "Review": item.get("review", ""),
                            "ML Prediction": ml_sent,
                            "ML Confidence (%)": round(ml_conf * 100, 1),
                            "AI Prediction": ai_sent,
                            "AI Confidence (%)": round(ai_conf * 100, 1),
                            "AI Polarity": round(ai_pol, 3),
                            "Final Prediction": cons_sent,
                            "ML & AI Agree": "Yes" if is_agr else "No",
                            "AI Summary": item.get("ai_summary", ""),
                        }
                        rows.append(rec)
                        history_batch.append({
                            "review": rec["Review"],
                            "direct_model": {"sentiment": ml_sent, "confidence": ml_conf},
                            "ai_prediction": {
                                "sentiment": ai_sent,
                                "confidence": ai_conf,
                                "polarity_score": ai_pol,
                                "engine": "FastAPI AI Agent",
                            },
                            "combined_consensus": {"final_sentiment": cons_sent},
                        })
                    if progress_bar is not None:
                        progress_bar.progress(1.0)
        except Exception:
            used_api = False

    if not used_api:
        t0 = time.perf_counter()
        ml_batch = predict_batch_direct_model(clean_reviews, model_name=model_name)
        total_n = max(1, len(clean_reviews))
        progress_step = max(25, total_n // 25)
        for idx, (txt, ml_res) in enumerate(zip(clean_reviews, ml_batch), start=1):
            ai_res = generate_ai_review_insights(txt, ai_provider="local")
            ml_sent = ml_res["sentiment"]
            ml_conf = float(ml_res["confidence"])
            ai_sent = ai_res["sentiment"]
            ai_conf = float(ai_res["confidence"])
            ai_pol = float(ai_res["polarity_score"])
            is_agr = ml_sent == ai_sent
            cons_sent = ml_sent if is_agr else (ai_sent if ai_conf >= ml_conf else ml_sent)

            _collect_highlights(ai_res)

            rows.append({
                "#": idx,
                "Review": txt,
                "ML Prediction": ml_sent,
                "ML Confidence (%)": round(ml_conf * 100, 1),
                "AI Prediction": ai_sent,
                "AI Confidence (%)": round(ai_conf * 100, 1),
                "AI Polarity": round(ai_pol, 3),
                "Final Prediction": cons_sent,
                "ML & AI Agree": "Yes" if is_agr else "No",
                "AI Summary": ai_res.get("summary", ""),
            })
            history_batch.append({
                "review": txt,
                "direct_model": ml_res,
                "ai_prediction": ai_res,
                "combined_consensus": {"final_sentiment": cons_sent},
            })

            if progress_bar is not None and (idx % progress_step == 0 or idx == total_n):
                progress_bar.progress(idx / total_n)
        served_via = f"Direct Local Batch Engine • {round((time.perf_counter() - t0) * 1000, 1)} ms"

    record_bulk_predictions(history_batch, source="Bulk CSV")

    df_bulk = pd.DataFrame(rows)
    total = len(df_bulk)
    pos_c = int((df_bulk["Final Prediction"] == "Positive").sum())
    neg_c = int((df_bulk["Final Prediction"] == "Negative").sum())
    neu_c = int((df_bulk["Final Prediction"] == "Neutral").sum())
    agree_c = int((df_bulk["ML & AI Agree"] == "Yes").sum())

    avg_ml_conf = round(float(df_bulk["ML Confidence (%)"].mean()), 1)
    avg_ai_conf = round(float(df_bulk["AI Confidence (%)"].mean()), 1)
    avg_pol = round(float(df_bulk["AI Polarity"].mean()), 3)
    agree_pct = round((agree_c / max(1, total)) * 100, 1)

    if pos_c > neg_c and pos_c >= neu_c:
        bulk_tone = "Mostly Positive"
    elif neg_c > pos_c and neg_c >= neu_c:
        bulk_tone = "Mostly Negative"
    else:
        bulk_tone = "Mixed / Balanced"

    ai_bulk_summary = (
        f"Analyzed {total} customer reviews ({bulk_tone}): "
        f"{pos_c} Positive ({round(pos_c / max(1, total) * 100, 1)}%), "
        f"{neg_c} Negative ({round(neg_c / max(1, total) * 100, 1)}%), and "
        f"{neu_c} Neutral ({round(neu_c / max(1, total) * 100, 1)}%). "
        f"ML and AI Agent agreed on {agree_pct}% of reviews."
    )

    if not strengths_pool:
        strengths_pool = [f"{pos_c} positive customer experiences detected" if pos_c else "No major positive themes detected"]
    if not issues_pool:
        issues_pool = [f"{neg_c} negative customer complaints detected" if neg_c else "No critical issues detected"]
    if not suggestions_pool:
        suggestions_pool = ["Monitor negative reviews for recurring product or service issues."]

    return {
        "filename": filename,
        "model_used": AVAILABLE_MODELS.get(model_name, model_name),
        "served_via": served_via,
        "total": total,
        "positive": pos_c,
        "negative": neg_c,
        "neutral": neu_c,
        "pos_pct": round((pos_c / max(1, total)) * 100, 1),
        "neg_pct": round((neg_c / max(1, total)) * 100, 1),
        "neu_pct": round((neu_c / max(1, total)) * 100, 1),
        "avg_ml_conf": avg_ml_conf,
        "avg_ai_conf": avg_ai_conf,
        "avg_polarity": avg_pol,
        "agreement_pct": agree_pct,
        "bulk_tone": bulk_tone,
        "ai_bulk_summary": ai_bulk_summary,
        "top_strengths": strengths_pool[:4],
        "top_issues": issues_pool[:4],
        "top_suggestions": suggestions_pool[:4],
        "results_df": df_bulk,
    }


def ask_agent_question(review_text: str, question: str, ai_result: Dict[str, Any]) -> Dict[str, Any]:
    try:
        resp = requests.post(
            f"{API_URL}/ai/chat",
            json={"review": review_text, "question": question, "ai_provider": "auto"},
            timeout=(_API_CONNECT_TIMEOUT, 15),
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return ask_ai_agent(review_text=review_text, question=question, ai_result=ai_result, ai_provider="auto")


def load_real_model_metrics() -> pd.DataFrame:
    comp_file = os.path.join(ROOT_DIR, "artifacts", "model_comparison.csv")
    rows = []
    if os.path.exists(comp_file):
        comp_df = pd.read_csv(comp_file)
        for _, row in comp_df.iterrows():
            model_key = str(row["model"])
            report_path = os.path.join(ROOT_DIR, "artifacts", f"{model_key}_report.json")
            prec, rec, f1_w = None, None, float(row.get("macro_f1", 0.0))
            if os.path.exists(report_path):
                try:
                    with open(report_path, "r", encoding="utf-8") as f:
                        rep = json.load(f)
                    w_avg = rep.get("weighted avg", {})
                    prec = round(float(w_avg.get("precision", 0.0)), 4)
                    rec = round(float(w_avg.get("recall", 0.0)), 4)
                except Exception:
                    pass
            rows.append({
                "Model": AVAILABLE_MODELS.get(model_key, model_key),
                "Accuracy": round(float(row["accuracy"]), 4),
                "F1 Score": round(f1_w, 4),
                "Precision": prec if prec is not None else round(f1_w, 4),
                "Recall": rec if rec is not None else round(float(row["accuracy"]), 4),
            })
    return pd.DataFrame(rows)


def fetch_api_telemetry() -> Dict[str, Any]:
    info = {
        "api_online": False,
        "health_latency_ms": 0.0,
        "total_requests": 0,
        "total_predictions": st.session_state.stats["total"],
        "error_rate_pct": 0.0,
        "avg_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "latency_history_ms": [],
    }
    try:
        t0 = time.perf_counter()
        h_resp = requests.get(f"{API_URL}/health", timeout=(_API_CONNECT_TIMEOUT, 1.5))
        info["health_latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if h_resp.status_code == 200:
            info["api_online"] = True
            m_resp = requests.get(f"{API_URL}/metrics/summary", timeout=(_API_CONNECT_TIMEOUT, 1.5))
            if m_resp.status_code == 200:
                m_data = m_resp.json()
                info.update({
                    "total_requests": m_data.get("total_requests", 0),
                    "total_predictions": m_data.get("total_predictions", 0),
                    "error_rate_pct": m_data.get("error_rate_pct", 0.0),
                    "avg_latency_ms": m_data.get("avg_latency_ms", 0.0),
                    "p95_latency_ms": m_data.get("p95_latency_ms", 0.0),
                    "latency_history_ms": m_data.get("latency_history_ms", []),
                })
    except Exception:
        pass
    return info


def sentiment_color(sentiment: str) -> str:
    if sentiment == "Positive":
        return "#16a34a"
    if sentiment == "Negative":
        return "#dc2626"
    return "#d97706"


# -----------------------------------------------------------------------------
# High-Contrast CSS
# -----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #f1f5f9;
    color: #0f172a;
}

[data-testid="stSidebar"] {
    background-color: #0f172a;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio label p {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] button {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #475569 !important;
}
[data-testid="stSidebar"] button p {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] button:hover {
    background-color: #2563eb !important;
    border-color: #3b82f6 !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #cbd5e1 !important;
    border-radius: 14px !important;
    padding: 4px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

.header-banner {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    color: #ffffff;
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.2);
}
.header-banner h1 {
    font-size: 24px;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
}
.header-banner p {
    font-size: 13px;
    color: #dbeafe;
    margin: 4px 0 0 0;
}
.header-pill {
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.35);
    color: #ffffff;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 700;
}

.kpi-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    padding: 16px 18px;
    display: flex;
    align-items: center;
    gap: 14px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.kpi-icon {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    flex-shrink: 0;
}
.kpi-icon.blue   { background: #dbeafe; color: #1d4ed8; }
.kpi-icon.green  { background: #dcfce7; color: #15803d; }
.kpi-icon.red    { background: #fee2e2; color: #b91c1c; }
.kpi-icon.yellow { background: #fef3c7; color: #b45309; }

.kpi-val {
    font-size: 24px;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.1;
}
.kpi-pct {
    font-size: 13px;
    font-weight: 600;
    color: #475569;
}
.kpi-lbl {
    font-size: 13px;
    font-weight: 600;
    color: #475569;
    margin-top: 3px;
}

.pred-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Chart Styling Helper
# -----------------------------------------------------------------------------
def _apply_clean_chart_theme(fig: go.Figure, title_text: str, height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(text=title_text, font=dict(size=15, color="#0f172a", family="Plus Jakarta Sans")),
        font=dict(color="#0f172a", family="Plus Jakarta Sans", size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=height,
        margin=dict(l=20, r=20, t=50, b=25),
        legend=dict(font=dict(color="#0f172a", size=11)),
    )
    return fig


# -----------------------------------------------------------------------------
# 4 Best Graphs for Single Review
# -----------------------------------------------------------------------------
def render_single_review_graphs(analysis: Dict[str, Any]):
    dm = analysis.get("direct_model", {})
    ai = analysis.get("ai_prediction", {})
    all_models = analysis.get("all_models", [])
    clause_scores = ai.get("clause_scores", [])
    ai_probs = ai.get("probabilities", {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33})

    st.subheader("📊 Single Review Prediction Graphs (4 Key Charts)")

    g1, g2 = st.columns(2)

    with g1:
        with st.container(border=True):
            conf_rows = []
            for m in all_models:
                short_name = m.get("model_name", m.get("model_key", "Model")).replace("Direct Model Consensus Ensemble", "Ensemble")
                conf_rows.append({
                    "Predictor": short_name,
                    "Confidence (%)": round(float(m.get("confidence", 0.5)) * 100, 1),
                    "Sentiment": m.get("sentiment", "Neutral"),
                })
            conf_rows.append({
                "Predictor": "AI Agent",
                "Confidence (%)": round(float(ai.get("confidence", 0.5)) * 100, 1),
                "Sentiment": ai.get("sentiment", "Neutral"),
            })
            df_conf = pd.DataFrame(conf_rows)
            fig_conf = px.bar(
                df_conf,
                x="Confidence (%)",
                y="Predictor",
                color="Sentiment",
                orientation="h",
                text="Confidence (%)",
                color_discrete_map={"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"},
            )
            fig_conf.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_conf.update_xaxes(range=[0, 112], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_conf.update_yaxes(tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_conf, "1. Confidence Comparison Across Models & AI", height=320)
            st.plotly_chart(fig_conf, width="stretch")

    with g2:
        with st.container(border=True):
            labels = list(ai_probs.keys())
            values = [round(float(v) * 100, 1) for v in ai_probs.values()]
            colors = [sentiment_color(lbl) for lbl in labels]
            fig_donut = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                textinfo="label+percent",
                textfont=dict(color="#0f172a", size=13),
            )])
            _apply_clean_chart_theme(fig_donut, "2. Sentiment Probability Breakdown (%)", height=320)
            st.plotly_chart(fig_donut, width="stretch")

    g3, g4 = st.columns(2)

    with g3:
        with st.container(border=True):
            prob_rows = []
            for m in all_models:
                probs = m.get("probabilities", {})
                short_name = m.get("model_name", m.get("model_key", "Model")).replace("Direct Model Consensus Ensemble", "Ensemble")
                for cls_lbl in ("Positive", "Neutral", "Negative"):
                    prob_rows.append({
                        "Model": short_name,
                        "Sentiment": cls_lbl,
                        "Probability (%)": round(float(probs.get(cls_lbl, 0.0)) * 100, 1),
                    })
            for cls_lbl in ("Positive", "Neutral", "Negative"):
                prob_rows.append({
                    "Model": "AI Agent",
                    "Sentiment": cls_lbl,
                    "Probability (%)": round(float(ai_probs.get(cls_lbl, 0.0)) * 100, 1),
                })

            df_probs = pd.DataFrame(prob_rows)
            fig_bar = px.bar(
                df_probs,
                x="Model",
                y="Probability (%)",
                color="Sentiment",
                barmode="group",
                color_discrete_map={"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"},
            )
            fig_bar.update_xaxes(tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_bar.update_yaxes(range=[0, 105], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_bar, "3. ML Models vs AI Agent Class Probabilities", height=320)
            st.plotly_chart(fig_bar, width="stretch")

    with g4:
        with st.container(border=True):
            if len(clause_scores) >= 2:
                df_cl = pd.DataFrame(clause_scores)
                fig_flow = go.Figure()
                fig_flow.add_trace(go.Bar(
                    x=df_cl["label"],
                    y=df_cl["polarity"],
                    marker_color=[sentiment_color(s) for s in df_cl["sentiment"]],
                    text=[f"{p:+.2f}" for p in df_cl["polarity"]],
                    textposition="outside",
                    hovertext=df_cl["clause"],
                    name="Part Score",
                ))
                fig_flow.add_trace(go.Scatter(
                    x=df_cl["label"],
                    y=df_cl["polarity"],
                    mode="lines+markers",
                    line=dict(color="#1d4ed8", width=2.5),
                    marker=dict(size=7, color="#1d4ed8"),
                    name="Trend",
                ))
                fig_flow.add_hline(y=0, line_dash="dash", line_color="#64748b")
                fig_flow.update_xaxes(tickfont=dict(color="#0f172a"), title="Review Sections")
                fig_flow.update_yaxes(range=[-1.2, 1.2], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title="Sentiment Score")
                _apply_clean_chart_theme(fig_flow, "4. Review Part-by-Part Sentiment Shift", height=320)
                st.plotly_chart(fig_flow, width="stretch")
            else:
                dm_probs = dm.get("probabilities", {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33})
                classes = ["Positive", "Neutral", "Negative"]
                fig_area = go.Figure()
                fig_area.add_trace(go.Scatter(
                    x=classes,
                    y=[round(float(dm_probs.get(c, 0.0)) * 100, 1) for c in classes],
                    mode="lines+markers",
                    name=dm.get("model_name", "Selected ML Model"),
                    line=dict(color="#2563eb", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.14)",
                ))
                fig_area.add_trace(go.Scatter(
                    x=classes,
                    y=[round(float(ai_probs.get(c, 0.0)) * 100, 1) for c in classes],
                    mode="lines+markers",
                    name="AI Agent",
                    line=dict(color="#16a34a", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(22, 163, 74, 0.14)",
                ))
                fig_area.update_xaxes(tickfont=dict(color="#0f172a"), title="Sentiment Class")
                fig_area.update_yaxes(range=[0, 105], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title="Probability (%)")
                _apply_clean_chart_theme(fig_area, "4. Selected ML Model vs AI Sentiment Curve", height=320)
                st.plotly_chart(fig_area, width="stretch")


# -----------------------------------------------------------------------------
# 4 Best Graphs for Bulk Data Analysis
# -----------------------------------------------------------------------------
def render_bulk_analysis_graphs(bulk: Dict[str, Any]):
    df_bulk = bulk["results_df"]
    st.subheader("📊 Bulk Data Analysis Graphs (4 Key Charts)")

    b1, b2 = st.columns(2)

    with b1:
        with st.container(border=True):
            fig_pie = go.Figure(data=[go.Pie(
                labels=["Positive", "Neutral", "Negative"],
                values=[bulk["positive"], bulk["neutral"], bulk["negative"]],
                hole=0.52,
                marker=dict(colors=["#16a34a", "#d97706", "#dc2626"], line=dict(color="#ffffff", width=2)),
                textinfo="label+value+percent",
                textfont=dict(color="#0f172a", size=12),
            )])
            _apply_clean_chart_theme(fig_pie, "1. Bulk Sentiment Distribution", height=320)
            st.plotly_chart(fig_pie, width="stretch")

    with b2:
        with st.container(border=True):
            comp_rows = []
            for s in ("Positive", "Neutral", "Negative"):
                comp_rows.append({"Engine": "ML Model", "Sentiment": s, "Reviews": int((df_bulk["ML Prediction"] == s).sum())})
                comp_rows.append({"Engine": "AI Agent", "Sentiment": s, "Reviews": int((df_bulk["AI Prediction"] == s).sum())})
                comp_rows.append({"Engine": "Final Consensus", "Sentiment": s, "Reviews": int((df_bulk["Final Prediction"] == s).sum())})
            df_comp = pd.DataFrame(comp_rows)
            fig_comp = px.bar(
                df_comp,
                x="Sentiment",
                y="Reviews",
                color="Engine",
                barmode="group",
                text="Reviews",
                color_discrete_map={"ML Model": "#2563eb", "AI Agent": "#16a34a", "Final Consensus": "#7c3aed"},
            )
            fig_comp.update_traces(textposition="outside")
            fig_comp.update_xaxes(tickfont=dict(color="#0f172a"))
            fig_comp.update_yaxes(gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_comp, "2. ML vs AI vs Consensus Count Comparison", height=320)
            st.plotly_chart(fig_comp, width="stretch")

    b3, b4 = st.columns(2)

    with b3:
        with st.container(border=True):
            trend_df = df_bulk
            if len(df_bulk) > _MAX_TREND_POINTS:
                step = max(1, len(df_bulk) // _MAX_TREND_POINTS)
                trend_df = df_bulk.iloc[::step]
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=trend_df["#"],
                y=trend_df["AI Polarity"],
                mode="lines+markers",
                name="AI Polarity (-1 to +1)",
                line=dict(color="#2563eb", width=2.5),
                marker=dict(size=6, color=[sentiment_color(s) for s in trend_df["Final Prediction"]]),
            ))
            fig_trend.add_hline(y=0, line_dash="dash", line_color="#64748b")
            fig_trend.update_xaxes(title="Review #", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_trend.update_yaxes(range=[-1.15, 1.15], title="Polarity", gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_trend, "3. Review-by-Review Sentiment Polarity Trend", height=320)
            st.plotly_chart(fig_trend, width="stretch")

    with b4:
        with st.container(border=True):
            fig_hist = px.histogram(
                df_bulk,
                x="AI Confidence (%)",
                color="Final Prediction",
                nbins=10,
                barmode="overlay",
                color_discrete_map={"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"},
            )
            fig_hist.update_xaxes(range=[40, 102], title="Confidence (%)", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_hist.update_yaxes(title="Review Count", gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_hist, "4. Prediction Confidence Distribution", height=320)
            st.plotly_chart(fig_hist, width="stretch")


# -----------------------------------------------------------------------------
# Single Review Output Renderer
# -----------------------------------------------------------------------------
def render_single_review_output(analysis: Dict[str, Any]):
    dm = analysis.get("direct_model", {})
    ai = analysis.get("ai_prediction", {})
    cons = analysis.get("combined_consensus", {})

    st.markdown("### 💬 Single Review Prediction & Analysis")
    st.caption(f"Route: {analysis.get('_served_via', 'Direct Engine')}")

    c1, c2, c3 = st.columns(3)
    with c1:
        ml_sent = dm.get("sentiment", "Neutral")
        ml_conf = round(float(dm.get("confidence", 0.5)) * 100, 1)
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid {sentiment_color(ml_sent)};">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">ML MODEL PREDICTION</div>
            <div style="font-size: 28px; font-weight: 800; color: {sentiment_color(ml_sent)}; margin: 6px 0;">{ml_sent}</div>
            <div style="font-size: 14px; color: #0f172a;">Confidence: <strong>{ml_conf}%</strong></div>
            <div style="font-size: 12px; color: #475569; margin-top: 4px;">Model: {dm.get('model_name', 'ML Model')}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        ai_sent = ai.get("sentiment", "Neutral")
        ai_conf = round(float(ai.get("confidence", 0.5)) * 100, 1)
        ai_pol = float(ai.get("polarity_score", 0.0))
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid {sentiment_color(ai_sent)};">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">AI AGENT PREDICTION</div>
            <div style="font-size: 28px; font-weight: 800; color: {sentiment_color(ai_sent)}; margin: 6px 0;">{ai_sent}</div>
            <div style="font-size: 14px; color: #0f172a;">Confidence: <strong>{ai_conf}%</strong> &nbsp;|&nbsp; Score: <strong>{ai_pol:+.3f}</strong></div>
            <div style="font-size: 12px; color: #475569; margin-top: 4px;">Agent: {ai.get('engine', 'AI Review Agent')}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        f_sent = cons.get("final_sentiment", ai_sent)
        f_conf = round(float(cons.get("confidence", 0.5)) * 100, 1)
        agree_txt = "ML + AI Agree" if cons.get("agreement", True) else "AI-Resolved Consensus"
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid #2563eb;">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">FINAL CONSENSUS</div>
            <div style="font-size: 28px; font-weight: 800; color: {sentiment_color(f_sent)}; margin: 6px 0;">{f_sent}</div>
            <div style="font-size: 14px; color: #0f172a;">Combined Confidence: <strong>{f_conf}%</strong></div>
            <div style="font-size: 12px; color: #475569; margin-top: 4px;">{agree_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("🤖 AI Agent Prediction & Output")
        st.markdown(f"**Summary:** {ai.get('summary', '')}")
        st.markdown(f"**AI Reasoning:** {ai.get('reasoning', '')}")
        st.markdown(f"**Recommended Action:** {ai.get('actionable_recommendation', '')}")

        col_s, col_i, col_r = st.columns(3)
        with col_s:
            st.markdown("**Key Strengths**")
            for item in ai.get("key_strengths", []):
                st.success(item)
        with col_i:
            st.markdown("**Key Issues**")
            for item in ai.get("key_issues", []):
                st.warning(item)
        with col_r:
            st.markdown("**Suggestions**")
            for item in ai.get("suggestions", []):
                st.info(item)

        st.markdown("---")
        st.markdown("**💬 Ask AI Agent About This Review**")
        q_col1, q_col2 = st.columns([3.5, 1])
        with q_col1:
            user_q = st.text_input(
                "Ask a follow-up question",
                placeholder="e.g. Why was this predicted negative? / Write a customer reply / What should we fix?",
                label_visibility="collapsed",
                key="agent_question_input",
            )
        with q_col2:
            ask_btn = st.button("Ask AI Agent", type="primary", width="stretch", key="btn_ask_agent")

        if ask_btn and user_q.strip():
            with st.spinner("AI Agent thinking..."):
                ans = ask_agent_question(analysis.get("review", ""), user_q.strip(), ai)
                st.session_state.agent_chat_history.append({
                    "question": user_q.strip(),
                    "answer": ans.get("answer", ""),
                    "engine": ans.get("engine", "AI Agent"),
                })

        for msg in reversed(st.session_state.agent_chat_history[-3:]):
            st.markdown(f"**You:** {msg['question']}")
            st.info(f"**AI Agent ({msg['engine']}):** {msg['answer']}")

    render_single_review_graphs(analysis)


# -----------------------------------------------------------------------------
# Bulk Data Analysis Output Renderer
# -----------------------------------------------------------------------------
def render_bulk_analysis_output(bulk: Dict[str, Any], key_prefix: str = "bulk"):
    st.markdown("### ☁️ Bulk Review Prediction & Data Analysis")
    st.caption(f"Dataset: **{bulk['filename']}** &nbsp;|&nbsp; Model: **{bulk['model_used']}** &nbsp;|&nbsp; Route: {bulk['served_via']}")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid #2563eb;">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">BULK TOTAL ANALYZED</div>
            <div style="font-size: 28px; font-weight: 800; color: #0f172a; margin: 6px 0;">{bulk['total']:,}</div>
            <div style="font-size: 13px; color: #475569;">Overall Tone: <strong>{bulk['bulk_tone']}</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with b2:
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid #16a34a;">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">POSITIVE REVIEWS</div>
            <div style="font-size: 28px; font-weight: 800; color: #16a34a; margin: 6px 0;">{bulk['positive']} <span style="font-size: 15px;">({bulk['pos_pct']}%)</span></div>
            <div style="font-size: 13px; color: #475569;">Avg AI Confidence: <strong>{bulk['avg_ai_conf']}%</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with b3:
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid #dc2626;">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">NEGATIVE REVIEWS</div>
            <div style="font-size: 28px; font-weight: 800; color: #dc2626; margin: 6px 0;">{bulk['negative']} <span style="font-size: 15px;">({bulk['neg_pct']}%)</span></div>
            <div style="font-size: 13px; color: #475569;">Avg ML Confidence: <strong>{bulk['avg_ml_conf']}%</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with b4:
        st.markdown(f"""
        <div class="pred-card" style="border-top: 4px solid #d97706;">
            <div style="font-size: 12px; color: #475569; font-weight: 700;">NEUTRAL & AGREEMENT</div>
            <div style="font-size: 28px; font-weight: 800; color: #d97706; margin: 6px 0;">{bulk['neutral']} <span style="font-size: 15px;">({bulk['neu_pct']}%)</span></div>
            <div style="font-size: 13px; color: #475569;">ML & AI Agree: <strong>{bulk['agreement_pct']}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("🤖 AI Agent Bulk Dataset Insights")
        st.markdown(f"**Executive Dataset Summary:** {bulk['ai_bulk_summary']}")
        c_s, c_i, c_r = st.columns(3)
        with c_s:
            st.markdown("**Top Strengths Found**")
            for s in bulk["top_strengths"]:
                st.success(s)
        with c_i:
            st.markdown("**Top Issues Found**")
            for iss in bulk["top_issues"]:
                st.warning(iss)
        with c_r:
            st.markdown("**Recommended Actions**")
            for sug in bulk["top_suggestions"]:
                st.info(sug)

    render_bulk_analysis_graphs(bulk)

    with st.container(border=True):
        st.subheader("📄 Bulk Review Prediction Results")
        filter_sent = st.selectbox(
            "Filter by Final Prediction",
            options=["All", "Positive", "Negative", "Neutral"],
            key=f"{key_prefix}_filter_sent",
        )
        df_show = bulk["results_df"]
        if filter_sent != "All":
            df_show = df_show[df_show["Final Prediction"] == filter_sent]
        if len(df_show) > _MAX_TABLE_PREVIEW_ROWS:
            st.caption(f"Showing first {_MAX_TABLE_PREVIEW_ROWS:,} of {len(df_show):,} rows below (use Download CSV for all rows).")
            st.dataframe(df_show.head(_MAX_TABLE_PREVIEW_ROWS), hide_index=True, width="stretch")
        else:
            st.dataframe(df_show, hide_index=True, width="stretch")
        st.download_button(
            "📥 Download Bulk Analysis CSV",
            data=df_show.to_csv(index=False).encode("utf-8"),
            file_name="bulk_review_analysis.csv",
            mime="text/csv",
            key=f"{key_prefix}_download_csv",
        )


# -----------------------------------------------------------------------------
# Sidebar Navigation (Clean — No AI Agent Settings Clutter)
# -----------------------------------------------------------------------------
PAGE_LIST = [
    "Input & Prediction",
    "Bulk Prediction",
    "Total Predictions Analytics",
    "Model Performance",
    "API & System Status",
]

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 14px 4px; border-bottom: 1px solid #334155; margin-bottom: 14px;">
        <div style="font-size: 32px;">⭐</div>
        <div style="font-size: 18px; font-weight: 800; color: #ffffff;">Review Prediction<br>& AI System</div>
    </div>
    """, unsafe_allow_html=True)

    nav_icons = {
        "Input & Prediction": "💬",
        "Bulk Prediction": "☁️",
        "Total Predictions Analytics": "📊",
        "Model Performance": "🏆",
        "API & System Status": "🖥️",
    }
    current_idx = PAGE_LIST.index(st.session_state.current_page) if st.session_state.current_page in PAGE_LIST else 0
    selected_nav = st.radio(
        "Navigation",
        options=PAGE_LIST,
        index=current_idx,
        format_func=lambda x: f"{nav_icons.get(x, '•')}  {x}",
        label_visibility="collapsed",
    )
    if selected_nav != st.session_state.current_page:
        st.session_state.current_page = selected_nav
        st.rerun()

    st.markdown("---")
    if st.button("🗑️ Reset Total Predictions (0)", width="stretch", key="btn_reset_all"):
        st.session_state.prediction_history = []
        st.session_state.current_analysis = None
        st.session_state.bulk_analysis = None
        st.session_state.last_bulk_signature = None
        st.session_state.agent_chat_history = []
        st.session_state.review_input = ""
        recompute_stats_from_history()
        st.rerun()


# -----------------------------------------------------------------------------
# Top Header & Total Predictions Bar
# -----------------------------------------------------------------------------
st.markdown("""
<div class="header-banner">
    <div>
        <h1>Review Prediction & AI Intelligence System</h1>
        <p>Single Review & Bulk CSV Prediction with ML Models, AI Agent Output, and 4 Key Visualizations</p>
    </div>
    <div class="header-pill">● Live Input & Prediction</div>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon blue">🎯</div>
        <div>
            <div class="kpi-val">{st.session_state.stats['total']:,}</div>
            <div class="kpi-lbl">Total Predictions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon green">👍</div>
        <div>
            <div class="kpi-val">{st.session_state.stats['positive']:,} <span class="kpi-pct">({st.session_state.stats['pos_pct']}%)</span></div>
            <div class="kpi-lbl">Positive Predictions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon red">👎</div>
        <div>
            <div class="kpi-val">{st.session_state.stats['negative']:,} <span class="kpi-pct">({st.session_state.stats['neg_pct']}%)</span></div>
            <div class="kpi-lbl">Negative Predictions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon yellow">😐</div>
        <div>
            <div class="kpi-val">{st.session_state.stats['neutral']:,} <span class="kpi-pct">({st.session_state.stats['neu_pct']}%)</span></div>
            <div class="kpi-lbl">Neutral Predictions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 1: INPUT & PREDICTION (Shows Single + Bulk Bottom Functionalities Automatically)
# =============================================================================
if st.session_state.current_page == "Input & Prediction":
    in_c1, in_c2 = st.columns([1.4, 0.9])

    with in_c1:
        with st.container(border=True):
            st.subheader("💬 Single Review Input & Prediction")
            user_rev = st.text_area(
                "Enter customer review:",
                value=st.session_state.review_input,
                placeholder="Type or paste a review here to predict sentiment with ML + AI Agent...",
                height=120,
                key="home_single_review_input",
            )
            m_col, b1_col, b2_col = st.columns([1.5, 1.1, 0.8])
            with m_col:
                model_choice = st.selectbox(
                    "ML Model",
                    options=["best_model", "logistic_regression", "linear_svc", "multinomial_nb", "ensemble"],
                    format_func=lambda x: AVAILABLE_MODELS.get(x, x),
                    key="home_model_select",
                )
            with b1_col:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                btn_predict = st.button("▶ Predict Review", type="primary", width="stretch", key="btn_home_predict")
            with b2_col:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                btn_clear = st.button("Clear", width="stretch", key="btn_home_clear")

            if btn_clear:
                st.session_state.review_input = ""
                st.session_state.current_analysis = None
                st.session_state.agent_chat_history = []
                st.rerun()

            if btn_predict:
                if not user_rev.strip():
                    st.warning("Please enter a review before predicting.")
                else:
                    st.session_state.review_input = user_rev
                    st.session_state.agent_chat_history = []
                    with st.spinner("Running ML Model & AI Agent Prediction..."):
                        res = run_single_review_prediction(user_rev, model_name=model_choice)
                        st.session_state.current_analysis = res
                        record_prediction(res, source="Single Review")
                    st.rerun()

    with in_c2:
        with st.container(border=True):
            st.subheader("☁️ Bulk CSV Prediction (Auto-Analyze)")
            uploaded_csv = st.file_uploader("Upload CSV file:", type=["csv"], key="home_bulk_csv")
            if uploaded_csv is not None:
                try:
                    df_up = read_uploaded_csv(uploaded_csv)
                    default_col = detect_review_column(df_up)
                    col_idx = list(df_up.columns).index(default_col) if default_col in df_up.columns else 0
                    target_col = st.selectbox(
                        "Review Column (Auto-Detected)",
                        options=list(df_up.columns),
                        index=col_idx,
                        key="home_bulk_col",
                    )
                    bulk_sig = (uploaded_csv.name, getattr(uploaded_csv, "size", len(df_up)), target_col, model_choice)
                    btn_re_run = st.button("🚀 Re-Run Bulk Predictions", type="primary", width="stretch", key="btn_home_bulk")

                    # Automatically run bulk analysis as soon as CSV is uploaded or column changes
                    if st.session_state.last_bulk_signature != bulk_sig or btn_re_run:
                        reviews = df_up[target_col].dropna().astype(str).tolist()
                        progress = st.progress(0)
                        with st.spinner(f"Analyzing {len(reviews):,} reviews..."):
                            bulk_res = run_bulk_reviews_prediction(
                                reviews,
                                model_name=model_choice,
                                filename=uploaded_csv.name,
                                progress_bar=progress,
                            )
                        progress.empty()
                        st.session_state.last_bulk_signature = bulk_sig
                        if bulk_res is None:
                            st.warning("No non-empty text reviews found in the selected column.")
                        else:
                            st.session_state.bulk_analysis = bulk_res
                            st.rerun()
                except Exception as e:
                    st.error(f"Error processing CSV: {e}")
            else:
                st.info("Upload any CSV file here — bulk predictions & all 4 graphs will appear automatically below.")

    # Automatically show Single Review & Bulk Review bottom functionalities (no hidden tabs)
    if st.session_state.current_analysis is None and st.session_state.bulk_analysis is None:
        st.info("Enter a single review or upload a CSV file above to automatically view predictions, AI Agent insights, and 4 key graphs.")

    if st.session_state.current_analysis is not None:
        render_single_review_output(st.session_state.current_analysis)

    if st.session_state.bulk_analysis is not None:
        render_bulk_analysis_output(st.session_state.bulk_analysis, key_prefix="home_bulk")

    with st.container(border=True):
        st.subheader("📋 All Predictions Log (Single + Bulk)")
        if st.session_state.prediction_history:
            hist_df = pd.DataFrame(st.session_state.prediction_history).drop(
                columns=["_ai_conf_num", "_ml_conf_num"], errors="ignore"
            )
            if len(hist_df) > _MAX_TABLE_PREVIEW_ROWS:
                st.caption(f"Showing latest {_MAX_TABLE_PREVIEW_ROWS:,} of {len(hist_df):,} rows (use Download CSV for all rows).")
                st.dataframe(hist_df.tail(_MAX_TABLE_PREVIEW_ROWS), hide_index=True, width="stretch")
            else:
                st.dataframe(hist_df, hide_index=True, width="stretch")
            st.download_button(
                "📥 Download All Predictions CSV",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="total_predictions.csv",
                mime="text/csv",
            )
        else:
            st.info("Total Predictions is 0. Predict a single review or upload a CSV to record results.")


# =============================================================================
# PAGE 2: BULK PREDICTION (Auto-Run Full Bulk Data Analysis Page)
# =============================================================================
elif st.session_state.current_page == "Bulk Prediction":
    with st.container(border=True):
        st.subheader("☁️ Bulk Review Prediction & Data Analysis")
        uploaded_bulk = st.file_uploader("Upload CSV review file:", type=["csv"], key="bulk_page_csv")
        if uploaded_bulk is not None:
            try:
                raw_df = read_uploaded_csv(uploaded_bulk)
                default_col = detect_review_column(raw_df)
                col_idx = list(raw_df.columns).index(default_col) if default_col in raw_df.columns else 0
                st.write(f"Loaded **{len(raw_df)}** rows and columns: `{list(raw_df.columns)}`")
                b_c1, b_c2 = st.columns(2)
                with b_c1:
                    col_choice = st.selectbox("Select Review Column", options=list(raw_df.columns), index=col_idx, key="bulk_col_select")
                with b_c2:
                    model_bulk = st.selectbox(
                        "ML Model",
                        options=["best_model", "logistic_regression", "linear_svc", "multinomial_nb", "ensemble"],
                        format_func=lambda x: AVAILABLE_MODELS.get(x, x),
                        key="bulk_model_select",
                    )

                bulk_sig = ("page2", uploaded_bulk.name, getattr(uploaded_bulk, "size", len(raw_df)), col_choice, model_bulk)
                re_run_bulk = st.button("🚀 Re-Run Bulk Data Analysis", type="primary")
                if st.session_state.last_bulk_signature != bulk_sig or re_run_bulk:
                    review_list = raw_df[col_choice].dropna().astype(str).tolist()
                    progress = st.progress(0)
                    with st.spinner(f"Analyzing {len(review_list):,} reviews..."):
                        bulk_res = run_bulk_reviews_prediction(
                            review_list,
                            model_name=model_bulk,
                            filename=uploaded_bulk.name,
                            progress_bar=progress,
                        )
                    progress.empty()
                    st.session_state.last_bulk_signature = bulk_sig
                    if bulk_res is None:
                        st.warning("No non-empty text reviews found in the selected column.")
                    else:
                        st.session_state.bulk_analysis = bulk_res
                        st.rerun()
            except Exception as e:
                st.error(f"Failed to process CSV: {e}")
        else:
            st.info("Upload a CSV file to automatically run bulk ML + AI Agent predictions and view full bulk data analysis.")

    if st.session_state.bulk_analysis:
        render_bulk_analysis_output(st.session_state.bulk_analysis, key_prefix="bulk_page")


# =============================================================================
# PAGE 3: TOTAL PREDICTIONS ANALYTICS
# =============================================================================
elif st.session_state.current_page == "Total Predictions Analytics":
    with st.container(border=True):
        st.subheader("📊 Total Predictions Analytics (Single + Bulk Combined)")
        if not st.session_state.prediction_history:
            st.info("No predictions made yet. Run at least one single or bulk prediction to view charts.")
        else:
            hist_df = pd.DataFrame(st.session_state.prediction_history)
            a1, a2 = st.columns(2)
            with a1:
                fig_pie = go.Figure(data=[go.Pie(
                    labels=["Positive", "Negative", "Neutral"],
                    values=[
                        st.session_state.stats["positive"],
                        st.session_state.stats["negative"],
                        st.session_state.stats["neutral"],
                    ],
                    hole=0.48,
                    marker=dict(colors=["#16a34a", "#dc2626", "#d97706"], line=dict(color="#ffffff", width=2)),
                    textinfo="label+value+percent",
                    textfont=dict(color="#0f172a"),
                )])
                _apply_clean_chart_theme(fig_pie, "1. Total Predictions Sentiment Distribution", height=320)
                st.plotly_chart(fig_pie, width="stretch")

            with a2:
                src_rows = []
                for src in hist_df["Source"].unique():
                    sub = hist_df[hist_df["Source"] == src]
                    for sent in ("Positive", "Neutral", "Negative"):
                        src_rows.append({
                            "Source": src,
                            "Sentiment": sent,
                            "Count": int((sub["Final Prediction"] == sent).sum()),
                        })
                fig_src = px.bar(
                    pd.DataFrame(src_rows),
                    x="Source",
                    y="Count",
                    color="Sentiment",
                    barmode="group",
                    text="Count",
                    color_discrete_map={"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"},
                )
                fig_src.update_traces(textposition="outside")
                fig_src.update_xaxes(tickfont=dict(color="#0f172a"))
                fig_src.update_yaxes(gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
                _apply_clean_chart_theme(fig_src, "2. Single Review vs Bulk CSV Breakdown", height=320)
                st.plotly_chart(fig_src, width="stretch")

            a3, a4 = st.columns(2)
            with a3:
                hist_trend_df = hist_df
                if len(hist_df) > _MAX_TREND_POINTS:
                    step = max(1, len(hist_df) // _MAX_TREND_POINTS)
                    hist_trend_df = hist_df.iloc[::step]
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(
                    x=hist_trend_df["#"], y=hist_trend_df["Polarity"], mode="lines+markers",
                    name="AI Polarity Score", line=dict(color="#2563eb", width=2.5),
                    marker=dict(size=6, color=[sentiment_color(s) for s in hist_trend_df["Final Prediction"]]),
                ))
                fig_trend.add_hline(y=0, line_dash="dash", line_color="#64748b")
                fig_trend.update_xaxes(title="Prediction #", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
                fig_trend.update_yaxes(range=[-1.15, 1.15], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
                _apply_clean_chart_theme(fig_trend, "3. Polarity Trend Across Predictions", height=320)
                st.plotly_chart(fig_trend, width="stretch")

            with a4:
                fig_chist = px.histogram(
                    hist_df,
                    x="_ai_conf_num",
                    color="Final Prediction",
                    nbins=10,
                    barmode="overlay",
                    color_discrete_map={"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"},
                )
                fig_chist.update_xaxes(range=[40, 102], title="AI Confidence (%)", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
                fig_chist.update_yaxes(title="Count", gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
                _apply_clean_chart_theme(fig_chist, "4. Confidence Score Distribution", height=320)
                st.plotly_chart(fig_chist, width="stretch")

            clean_hist = hist_df.drop(columns=["_ai_conf_num", "_ml_conf_num"], errors="ignore")
            if len(clean_hist) > _MAX_TABLE_PREVIEW_ROWS:
                st.caption(f"Showing latest {_MAX_TABLE_PREVIEW_ROWS:,} of {len(clean_hist):,} rows.")
                st.dataframe(clean_hist.tail(_MAX_TABLE_PREVIEW_ROWS), hide_index=True, width="stretch")
            else:
                st.dataframe(clean_hist, hide_index=True, width="stretch")


# =============================================================================
# PAGE 4: MODEL PERFORMANCE
# =============================================================================
elif st.session_state.current_page == "Model Performance":
    with st.container(border=True):
        st.subheader("🏆 Trained Model Benchmark Metrics")
        metrics_df = load_real_model_metrics()
        if metrics_df.empty:
            st.warning("No model comparison artifacts found.")
        else:
            st.dataframe(metrics_df, hide_index=True, width="stretch")
            fig_perf = px.bar(
                metrics_df,
                x="Model",
                y=["Accuracy", "F1 Score", "Precision", "Recall"],
                barmode="group",
            )
            fig_perf.update_xaxes(tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_perf.update_yaxes(range=[0, 1.05], gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_perf, "Model Performance Comparison", height=350)
            st.plotly_chart(fig_perf, width="stretch")
            st.link_button("🧪 Open MLflow Tracking UI ↗", MLFLOW_URL, type="primary")


# =============================================================================
# PAGE 5: API & SYSTEM STATUS
# =============================================================================
elif st.session_state.current_page == "API & System Status":
    with st.container(border=True):
        st.subheader("🖥️ Live API & System Telemetry")
        tel = fetch_api_telemetry()
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("API Status", "Healthy" if tel["api_online"] else "Offline", f"{tel['health_latency_ms']} ms")
        with m2:
            st.metric("API Total Requests", tel["total_requests"])
        with m3:
            st.metric("API Total Predictions", tel["total_predictions"])
        with m4:
            st.metric("Avg / P95 Latency", f"{tel['avg_latency_ms']} ms", f"P95: {tel['p95_latency_ms']} ms")

        if tel["latency_history_ms"]:
            lat_df = pd.DataFrame({
                "Request #": list(range(1, len(tel["latency_history_ms"]) + 1)),
                "Latency (ms)": tel["latency_history_ms"],
            })
            fig_lat = px.area(lat_df, x="Request #", y="Latency (ms)")
            fig_lat.update_xaxes(tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            fig_lat.update_yaxes(gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))
            _apply_clean_chart_theme(fig_lat, "API Response Latency History (ms)", height=280)
            st.plotly_chart(fig_lat, width="stretch")
        else:
            st.info("No live API prediction requests recorded on the FastAPI server yet.")

        l1, l2, l3 = st.columns(3)
        with l1:
            st.link_button("📖 Open API Docs ↗", f"{API_URL}/docs", width="stretch", type="primary")
        with l2:
            st.link_button("🔥 Open Prometheus ↗", PROMETHEUS_URL, width="stretch")
        with l3:
            st.link_button("📈 Open Grafana ↗", GRAFANA_URL, width="stretch")


# -----------------------------------------------------------------------------
# Bottom Auto-Opened Panels: Prometheus & Grafana
# -----------------------------------------------------------------------------
def _check_service_online(url: str) -> bool:
    try:
        resp = requests.get(url, timeout=(0.25, 0.5))
        return resp.status_code < 500
    except Exception:
        return False


def _fetch_parsed_prometheus_metrics() -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "online": False,
        "total_requests": 0,
        "avg_duration_ms": 0.0,
        "endpoints_df": pd.DataFrame(),
    }
    try:
        resp = requests.get(f"{API_URL}/metrics", timeout=(0.25, 0.8))
        if resp.status_code != 200:
            return summary

        summary["online"] = True
        endpoint_rows = []
        dur_count = 0.0
        dur_sum = 0.0
        req_re = re.compile(
            r'^http_requests_total\{(?=[^}]*handler="([^"]+)")(?=[^}]*method="([^"]+)")(?=[^}]*status="([^"]+)")[^}]*\}\s+([0-9eE.+\-]+)'
        )

        for ln in resp.text.splitlines():
            if not ln or ln.startswith("#"):
                continue
            m = req_re.match(ln)
            if m:
                handler, method, status, val_str = m.groups()
                count_val = int(float(val_str))
                endpoint_rows.append({
                    "Endpoint": handler,
                    "Method": method,
                    "Status": status,
                    "Requests": count_val,
                })
                summary["total_requests"] += count_val
            elif ln.startswith("http_request_duration_highr_seconds_count "):
                dur_count = float(ln.split()[-1])
            elif ln.startswith("http_request_duration_highr_seconds_sum "):
                dur_sum = float(ln.split()[-1])

        if dur_count > 0:
            summary["avg_duration_ms"] = round((dur_sum / dur_count) * 1000, 2)
        if endpoint_rows:
            summary["endpoints_df"] = (
                pd.DataFrame(endpoint_rows)
                .sort_values("Requests", ascending=False)
                .reset_index(drop=True)
            )
    except Exception:
        pass
    return summary


st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    st.subheader("📡 Prometheus & Grafana")
    prom_online = _check_service_online(PROMETHEUS_INTERNAL_URL)
    graf_online = _check_service_online(GRAFANA_INTERNAL_URL)

    col_prom, col_graf = st.columns(2)

    with col_prom:
        st.markdown("**🔥 Prometheus**")
        if prom_online:
            components.iframe(PROMETHEUS_URL, height=400, scrolling=True)
        else:
            prom_data = _fetch_parsed_prometheus_metrics()
            if prom_data["online"]:
                p1, p2 = st.columns(2)
                with p1:
                    st.metric("Scraped HTTP Requests", prom_data["total_requests"])
                with p2:
                    st.metric("Avg Duration", f"{prom_data['avg_duration_ms']} ms")
                ep_df = prom_data["endpoints_df"]
                if not ep_df.empty:
                    fig_prom = px.bar(
                        ep_df,
                        x="Endpoint",
                        y="Requests",
                        color="Status",
                        text="Requests",
                        color_discrete_map={"2xx": "#16a34a", "4xx": "#d97706", "5xx": "#dc2626"},
                    )
                    fig_prom.update_traces(textposition="outside")
                    fig_prom.update_xaxes(tickfont=dict(color="#0f172a"))
                    fig_prom.update_yaxes(gridcolor="#e2e8f0", tickfont=dict(color="#0f172a"))
                    _apply_clean_chart_theme(fig_prom, "Prometheus HTTP Requests by Endpoint", height=250)
                    st.plotly_chart(fig_prom, width="stretch", key="footer_prom_chart")
                    st.dataframe(ep_df, hide_index=True, width="stretch")
                else:
                    st.info("Prometheus metrics active — send an API request to view endpoint counts.")
            else:
                st.info(f"Prometheus ({PROMETHEUS_URL}) and API /metrics are offline.")

    with col_graf:
        st.markdown("**📈 Grafana**")
        if graf_online:
            components.iframe(GRAFANA_URL, height=400, scrolling=True)
        else:
            tel_footer = fetch_api_telemetry()
            g1, g2 = st.columns(2)
            with g1:
                st.metric("API Status", "Healthy" if tel_footer["api_online"] else "Offline", f"{tel_footer['health_latency_ms']} ms")
                st.metric("Predictions", tel_footer["total_predictions"])
            with g2:
                st.metric("Requests", tel_footer["total_requests"])
                st.metric("Avg Latency", f"{tel_footer['avg_latency_ms']} ms")
            if tel_footer["latency_history_ms"]:
                lat_footer_df = pd.DataFrame({
                    "Request #": list(range(1, len(tel_footer["latency_history_ms"]) + 1)),
                    "Latency (ms)": tel_footer["latency_history_ms"],
                })
                fig_graf_fb = px.area(lat_footer_df, x="Request #", y="Latency (ms)")
                _apply_clean_chart_theme(fig_graf_fb, "Live Latency Telemetry", height=250)
                st.plotly_chart(fig_graf_fb, width="stretch", key="footer_graf_chart")
            else:
                st.caption(f"Grafana ({GRAFANA_URL}) offline; showing live API telemetry.")
