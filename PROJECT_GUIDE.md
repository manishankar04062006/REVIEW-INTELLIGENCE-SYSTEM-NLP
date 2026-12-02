# Customer Review Intelligence System (ReviewIQ)
## Comprehensive Project Overview, Architecture & Complete Run Guide

Welcome to the **Customer Review Intelligence System**. This document explains in detail **what the project does**, **how it works**, and **step-by-step instructions on how to run and use it**.

---

## 📑 Table of Contents
1. [What This Project Does](#1-what-this-project-does)
2. [Key Architecture & Core Features](#2-key-architecture--core-features)
   - [Direct Model Live Prediction](#a-direct-model-live-prediction-no-saved-database)
   - [AI Prediction Output & Contextual Reasoning](#b-ai-prediction-output--contextual-reasoning)
   - [Aspect-Based Sentiment Analysis (ABSA)](#c-aspect-based-sentiment-analysis-absa)
   - [Full MLOps & Observability Stack](#d-full-mlops--observability-stack)
3. [How to Run the Project (Step-by-Step)](#3-how-to-run-the-project-step-by-step)
   - [Method 1: One-Click Double-Tap (Recommended for Windows)](#method-1-one-click-double-tap-easiest)
   - [Method 2: Manual Terminal Commands (Native Python)](#method-2-manual-terminal-commands)
   - [Method 3: Full Docker Compose Stack](#method-3-full-docker-compose-stack)
4. [How to Use the Web Application](#4-how-to-use-the-web-application)
5. [FastAPI Endpoints & Integration](#5-fastapi-endpoints--integration)
6. [Project File Structure](#6-project-file-structure)
7. [Troubleshooting & FAQs](#7-troubleshooting--faqs)

---

## 1. What This Project Does

Customer reviews contain vital business intelligence, but raw text is noisy, contains mixed sentiments (e.g., *"great sound but terrible battery"*), and cannot be understood by naive keyword counters alone.

This project delivers an **end-to-end, production-grade NLP & AI intelligence system** that transforms unstructured customer reviews into actionable insights:
1. **Processes raw text** through standard NLP pipelines: sentence segmentation, tokenization, stop-word filtering with negation preservation, lemmatization, and TF-IDF numerical vectorization.
2. **Evaluates sentiment directly on trained Machine Learning models** (Logistic Regression, Linear SVC, Multinomial Naive Bayes, Ensemble) live on the fly.
3. **Generates deep AI Predictions** with real-valued polarity scores (`-1.00` to `+1.00`), discourse contrastive analysis (understanding which clause carries the real user sentiment), natural language executive summaries, and concrete business recommendations.
4. **Extracts fine-grained product aspects** (e.g., *battery, price, quality, connectivity, sound, delivery, service*) and diagnoses individual topic polarities.
5. **Provides an interactive Streamlit Web UI** for single-review exploration, batch multi-CSV processing, live dataset testing, and MLOps telemetry.

---

## 2. Key Architecture & Core Features

### A. Direct Model Live Prediction (No Saved Database)
Unlike systems that look up pre-computed static database rows, this project evaluates every input **directly through trained scikit-learn models** live in memory:
* **Models Available**:
  * **Logistic Regression**: High-interpretability model with calibrated class probabilities.
  * **Linear SVC**: Support Vector Classifier for sharp hyperplane decision margins.
  * **Multinomial Naive Bayes**: Fast probabilistic text classifier.
  * **Consensus Ensemble**: Multi-model consensus voting combining all models.
  * **Best Model**: Auto-selected top-performing model from training benchmarks.
* **On-the-Fly Probability Breakdown**: Returns calibrated percentages for Positive, Neutral, and Negative classes.
* **TF-IDF Feature Attribution**: Extracts the exact top keyword weights contributing to the prediction for that specific review.

### B. AI Prediction Output & Contextual Reasoning
Located in `src/features/ai_predictor.py`, the AI Review Intelligence Engine runs 100% locally and offline:
* **Continuous Polarity Score**: Delivers a floating-point polarity from `-1.00` (strongly negative) to `+1.00` (strongly positive).
* **Discourse & Conjunction Handling**: Analyzes transition markers (*"but", "however", "although", "yet"*). In customer reviews, clauses following "but" carry higher user emphasis.
* **AI Executive Summary**: Generates a clear one-sentence summary of the review's tone and primary satisfaction/friction drivers.
* **Linguistic Reasoning**: Explains *why* the sentiment was determined, highlighting negations, intensity markers, and aspect interactions.
* **Actionable Business Recommendations**: Automatically generates operational next steps for product, QA, logistics, or support teams.
* **Consensus Synthesis**: Compares the Direct Model and AI Engine outputs, highlighting whether both systems agree or offer complementary viewpoints.

### C. Aspect-Based Sentiment Analysis (ABSA)
Located in `src/features/aspect_extraction.py`:
* Detects granular topics across 10 domains: *price, quality, comfort, battery, sound, connectivity, delivery, performance, design, service*.
* Maps context clauses to their individual sentiments (Positive, Neutral, Negative).

### D. Full MLOps & Observability Stack
* **MLflow Tracking**: Experiment tracking database (`mlflow.db`) logging parameters, accuracy, macro-F1, and serialized model artifacts.
* **Prometheus Metrics**: Scrapes latency and request throughput via FastAPI Prometheus instrumentator.
* **Grafana Telemetry**: Interactive dashboards visualizing system performance.

---

## 3. How to Run the Project (Step-by-Step)

### Method 1: One-Click Double-Tap (Easiest)
For Windows users, simply **double-click either file**:
* **`start_project.bat`** (or **`start.bat`**)

**What happens automatically:**
1. Verifies your Python installation.
2. Checks and launches the **FastAPI Backend** on port `8000` in the background.
3. Checks and launches the **MLflow Tracking Server** on port `5000` in the background.
4. Automatically opens your default web browser to `http://localhost:8501`.
5. Starts the **ReviewIQ Streamlit Web Dashboard** in the foreground.
6. The terminal remains active showing live logs. To exit, press `Ctrl+C` in that terminal.

---

### Method 2: Manual Terminal Commands
If you prefer running services manually via PowerShell, CMD, or Linux/macOS terminal:

#### 1. Open Terminal in Project Directory
```powershell
cd C:\review-intelligence-nlp-main
```

#### 2. Start the FastAPI Backend (Port 8000)
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
*API is accessible at: `http://127.0.0.1:8000`*  
*Swagger Documentation: `http://127.0.0.1:8000/docs`*

#### 3. Start the Streamlit Dashboard (Port 8501)
In a second terminal window:
```powershell
python -m streamlit run dashboard\app.py --server.port 8501
```
*The web dashboard opens at: `http://localhost:8501`*

#### 4. (Optional) Start MLflow Tracking UI (Port 5000)
In a third terminal window:
```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 127.0.0.1
```
*MLflow UI is accessible at: `http://127.0.0.1:5000`*

---

### Method 3: Full Docker Compose Stack
If Docker Desktop is installed and running:
```bash
docker compose up -d
```
All 5 containerized services will start:
* **Streamlit App**: `http://localhost:8501`
* **FastAPI Backend**: `http://localhost:8000/docs`
* **MLflow UI**: `http://localhost:5000`
* **Prometheus**: `http://localhost:9090`
* **Grafana**: `http://localhost:3000`

To stop all Docker containers:
```bash
docker compose down
```

---

## 4. How to Use the Web Application

When `http://localhost:8501` opens in your browser, you will see the **ReviewIQ Dashboard**:

### Sidebar Controls
* **Select Active Direct Model**: Choose between *Best Model (Auto Selected)*, *Logistic Regression*, *Linear SVC*, *Multinomial Naive Bayes*, or *Direct Model Consensus Ensemble*.
* **Dashboard View**: Switch between *Full Dashboard*, *NLP Techniques Explorer*, *Single Review Analysis*, *Batch Analysis*, *Sentiment Insights*, or *Service Monitoring*.

### 1. Single Review Analysis
* Enter any customer review (or click one of the quick preset buttons, e.g., *"The headphones have clear sound but keep disconnecting"*).
* Click **🔍 Analyze Review with Direct Model & AI Engine**.
* View the results:
  * **Consensus Banner**: Confirms agreement or explains subtle divergence between engines.
  * **🎯 Direct Model Output Card**: Selected model name, predicted sentiment badge, numeric score, confidence %, class probability progress bars, and top TF-IDF keywords.
  * **🧠 AI Prediction Output Card**: AI sentiment, real-valued polarity score (`[-1.00 to +1.00]`), AI confidence, natural language executive summary, discourse reasoning, and actionable business recommendations.
  * **Aspect-Level Findings**: Table of detected topics (sound, connectivity, battery, etc.), context clauses, and polarities.

### 2. Batch Review Analysis (Multi-CSV)
* Upload one or more CSV files containing a `review` or `comments` column (or click **📋 Load Sample Reviews from Disk**).
* Click **🚀 Analyze All Reviews with Direct Model & AI Engine**.
* Review the live comparative results:
  * Model-AI Consensus Agreement Rate.
  * Side-by-side bar charts: Direct Model Sentiment Distribution vs. AI Sentiment Distribution.
  * Aspect cross-tabulation.
  * Click **⬇️ Download Results as CSV** to export all predictions.

### 3. NLP Techniques Explorer
* Inspect step-by-step transformations across 6 tabs:
  1. *NLTK Tokenization & Stemming*
  2. *spaCy Lemmatization & POS Tags*
  3. *TF-IDF Feature Representation*
  4. *Direct ML Classifier with Probabilities*
  5. *AI Prediction Output & Discourse Reasoning*
  6. *Aspect-Based Sentiment Analysis (ABSA)*

### 4. Sentiment Insights
* **Live Session Insights**: Visual graphs of reviews analyzed during your current session.
* **Live Corpus Testing**: Click **🚀 Run Live Direct Model & AI Inference on Test Dataset** to evaluate the active direct model live on the 200-review test corpus and view real-time accuracy and confusion matrices.

### 5. Service Monitoring & MLflow
* View real-time connection status for FastAPI, Prometheus, Grafana, and MLflow.
* Inspect trained experiment runs logged in `mlflow.db`.

---

## 5. FastAPI Endpoints & Integration

The FastAPI backend is fully documented with interactive Swagger docs at `http://127.0.0.1:8000/docs`.

### Key Endpoints:
* **`GET /health`**: Health check probe returning `{"status": "healthy"}`.
* **`GET /models`**: Returns available direct ML models.
* **`POST /analyze`**: Analyzes a review and returns both Direct Model output and AI Prediction output:
  ```json
  // Request
  {
    "review": "The headphones have clear sound but keep disconnecting.",
    "model": "logistic_regression"
  }

  // Response (excerpt)
  {
    "review": "The headphones have clear sound but keep disconnecting.",
    "direct_model": {
      "model_key": "logistic_regression",
      "model_name": "Logistic Regression (TF-IDF)",
      "sentiment": "Negative",
      "score": -1,
      "confidence": 0.54,
      "probabilities": { "Positive": 0.23, "Neutral": 0.23, "Negative": 0.54 }
    },
    "ai_prediction": {
      "sentiment": "Negative",
      "polarity_score": -0.20,
      "confidence": 0.72,
      "summary": "Dissatisfied overall due to issues in connectivity, despite praise for sound.",
      "reasoning": "Mixed feedback with contrastive shift: Positive points on 'sound' countered by negative experience with 'connectivity'.",
      "actionable_recommendation": "Investigate Bluetooth / wireless stability and firmware disconnect logs."
    },
    "combined_consensus": {
      "agreement": true,
      "final_sentiment": "Negative",
      "confidence": 0.68
    },
    "aspects": [
      { "aspect": "sound", "sentiment": "Positive", "sentence": "The headphones have clear sound" },
      { "aspect": "connectivity", "sentiment": "Negative", "sentence": "keep disconnecting." }
    ]
  }
  ```
* **`POST /nlp/pipeline`**: Full step-by-step pipeline breakdown including tokens, stems, lemmas, TF-IDF weights, direct model, and AI prediction.

---

## 6. Project File Structure

```text
review-intelligence-nlp-main/
│
├── start_project.bat         # Windows one-click launcher (calls start.bat)
├── start.bat                 # Fast launcher: starts FastAPI + MLflow + Streamlit + opens browser
├── start.sh                  # Linux / macOS / WSL startup script
├── PROJECT_GUIDE.md          # Complete project guide and instructions (this file)
├── README.md                 # Project README documentation
├── requirements.txt          # Python dependencies
├── mlflow.db                 # SQLite database for MLflow experiment tracking
│
├── api/
│   └── main.py               # FastAPI application with direct model & AI prediction endpoints
│
├── dashboard/
│   ├── app.py                # Streamlit Web Dashboard with dual-engine visualization
│   └── sample_reviews.csv    # Sample reviews for batch testing
│
├── src/
│   ├── features/
│   │   ├── nlp_pipeline.py   # Unified NLP pipeline + direct model loader & caching
│   │   ├── ai_predictor.py   # AI Review Intelligence Engine (valence + discourse reasoning)
│   │   └── aspect_extraction.py # Clause-based aspect extraction & lexicon sentiment
│   │
│   ├── models/
│   │   ├── train_model.py    # Model training script (Logistic Regression, LinearSVC, NaiveBayes)
│   │   └── log_mlflow.py     # Logs runs and metrics to MLflow
│   │
│   └── data/
│       ├── generate_dataset.py
│       └── prepare_data.py
│
├── artifacts/                # Trained scikit-learn models & comparison reports
│   ├── best_model.json
│   ├── logistic_regression.joblib
│   ├── linear_svc.joblib
│   ├── multinomial_nb.joblib
│   └── model_comparison.csv
│
├── data/
│   ├── processed/            # train.csv and test.csv
│   └── raw/
│
└── tests/
    ├── test_api.py           # Unit and integration tests for FastAPI & direct model endpoints
    └── test_aspect_extraction.py
```

---

## 7. Troubleshooting & FAQs

### Q1: The launcher closed immediately when I double-clicked it. Why?
* This was caused by Unix line endings (`LF`) in older batch files, which Windows `cmd.exe` cannot parse.
* **Fix Applied**: Both `start_project.bat` and `start.bat` have been converted to native Windows `CRLF` with delay-safe commands (`ping -n 2 127.0.0.1 >nul`). Double-clicking now launches properly and stays open.

### Q2: Can I run this without Docker?
* **Yes!** Docker is completely optional. Native Python mode runs FastAPI, MLflow, and Streamlit locally with zero Docker dependency.

### Q3: Does the AI Prediction Engine require an internet connection or paid API key?
* **No.** The built-in AI Review Intelligence Engine runs 100% locally on your machine using semantic intensity valence, discourse clause contrast weighting, and aspect impact synthesis. It has zero latency, zero cost, and works completely offline.

### Q4: How do I run the automated test suite?
Run pytest in terminal:
```powershell
python -m pytest tests/ -W ignore
```
All 11 tests pass with 0 errors.

### Q5: What if port 8501 or 8000 is already in use?
You can run Streamlit on an alternate port:
```powershell
python -m streamlit run dashboard\app.py --server.port 8502
```
And FastAPI:
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```
