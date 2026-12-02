# Customer Review Intelligence System — NLP + AI + MLOps

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.64.0-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-17%20Passed-brightgreen.svg)]()

A Customer Review Intelligence application combining **NLP Preprocessing**, **Direct Supervised ML Inference**, **AI Review Insights & Q&A**, **Aspect-Based Sentiment Analysis (ABSA)**, and an **MLOps & Observability Stack** (FastAPI, Streamlit, MLflow, Prometheus, Grafana, and Docker).

Works **100% offline out-of-the-box** with zero external API keys required, and optionally supports **Google Gemini** or **OpenAI** when configured via environment variables.

---

## 🛠️ Prerequisites & Installation

1. **Python 3.10+** installed and added to `PATH`.
2. Install dependencies from the project root (`c:\review-intelligence-nlp-main`):

```powershell
python -m pip install -r requirements.txt
```

3. *(Optional)* To enable external LLM insights (Gemini / OpenAI) instead of the built-in offline AI Review Agent, copy `.env.example` to `.env` and add your API key:

```powershell
copy .env.example .env
```

---

## 🚀 Running Steps

### Option 1: One-Click Windows Launcher (Recommended)

Double-click either file in the project root:
* **`start_project.bat`** or **`start.bat`**

What it does automatically:
1. Verifies your Python installation.
2. Starts the **FastAPI Backend** on `http://127.0.0.1:8000` (if not already running).
3. Starts the **MLflow Tracking Server** on `http://127.0.0.1:5000` (if not already running).
4. Opens your browser to `http://localhost:8501`.
5. Launches the **Streamlit Web Dashboard** in the foreground.

> Press `Ctrl+C` in the launcher window to stop Streamlit.

---

### Option 2: Manual Native Python Mode (Windows PowerShell / CMD)

Run each service from the project root directory (`cd c:\review-intelligence-nlp-main`):

**Terminal 1 — Start FastAPI Backend (Port 8000):**
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start Streamlit Dashboard (Port 8501):**
```powershell
python -m streamlit run dashboard\app.py --server.port 8501
```

**Terminal 3 *(Optional)* — Start MLflow Tracking UI (Port 5000):**
```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 127.0.0.1
```

Then open **`http://localhost:8501`** in your browser.

> **Note:** Even if the FastAPI backend is not running, the Streamlit dashboard automatically falls back to direct local inference so single and bulk predictions still work.

---

### Option 3: Linux / macOS / WSL

```bash
# First-time environment setup (if needed)
chmod +x setup_ubuntu.sh start.sh
./setup_ubuntu.sh

# Start all services (uses Docker Compose if Docker is running, otherwise Native Python)
./start.sh
```

---

### Option 4: Full Docker Compose Stack (Includes Prometheus & Grafana Servers)

When Docker Desktop / Docker Engine is running:

```powershell
docker compose up -d --build
```

Check running containers:
```powershell
docker compose ps
```

Stop all containers:
```powershell
docker compose down
```

---

## 🌐 Service Access URLs

| Service | URL | Purpose |
|---|---|---|
| **Streamlit Web Dashboard** | http://localhost:8501 | Single & Bulk CSV prediction UI + live charts |
| **FastAPI Swagger Docs** | http://127.0.0.1:8000/docs | Interactive REST API explorer |
| **FastAPI Prometheus Metrics** | http://127.0.0.1:8000/metrics | Raw Prometheus instrumentation endpoint |
| **MLflow Tracking UI** | http://127.0.0.1:5000 | Experiment runs & model comparison metrics |
| **Prometheus UI** *(Docker)* | http://127.0.0.1:9090 | Prometheus query & scrape UI |
| **Grafana Dashboard** *(Docker)* | http://127.0.0.1:3000 | Pre-provisioned API monitoring dashboard |

---

## 📊 Dashboard Pages & Features

1. **Input & Prediction**:
   * **Single Review Input & Prediction**: Choose an ML model (`Best Model`, `Logistic Regression`, `Linear SVC`, `Multinomial Naive Bayes`, or `Ensemble`) and view ML Prediction, AI Agent Prediction, Final Consensus, 4 key Plotly charts, and interactive AI Q&A (`Ask AI Agent`).
   * **Bulk CSV Prediction (Auto-Analyze)**: Upload any CSV file (`data/raw/price_cleaned_file.csv`, `data/processed/test.csv`, or your own CSV). The review column is auto-detected, vectorized ML + AI batch predictions run automatically, and results + 4 bulk charts + downloadable CSV appear below.
   * **All Predictions Log**: Combined table and CSV export for single and bulk predictions.
2. **Bulk Prediction**: Dedicated page for uploading and analyzing bulk CSV datasets with filtering and CSV export.
3. **Total Predictions Analytics**: Combined session distribution, Single vs. Bulk breakdown, polarity trend, and confidence distribution.
4. **Model Performance**: Displays benchmark metrics from `artifacts/model_comparison.csv` and links to MLflow.
5. **API & System Status**: Live FastAPI health check, request/prediction counters, average & P95 latency chart.
6. **Bottom Observability Panels (Prometheus & Grafana)**:
   * Automatically loads at the bottom of the dashboard.
   * Embeds live **Prometheus** (`:9090`) and **Grafana** (`:3000`) UIs via iframe when Docker services are running; otherwise automatically renders parsed Prometheus HTTP request charts/tables from `/metrics` and live Grafana-style latency telemetry.

---

## 📡 FastAPI Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service info, NLP techniques, available models, and endpoint list |
| `GET` | `/health` | Health check (`{"status": "healthy"}`) |
| `GET` | `/models` | Available supervised ML models |
| `GET` | `/metrics` | Prometheus metrics endpoint |
| `GET` | `/metrics/summary` | Live in-memory API request, sentiment, and latency telemetry |
| `POST` | `/analyze` | Single review ML, AI, consensus, and aspect sentiment analysis |
| `POST` | `/ai/predict` | Full single-review NLP pipeline, all-model comparison, and AI prediction |
| `POST` | `/nlp/pipeline` | Step-by-step tokenization, stop-word removal, stemming, lemmatization, TF-IDF, and predictions |
| `POST` | `/predict/bulk` | Batch inference for a list of reviews (`reviews`, `model`, `ai_provider`) |
| `POST` | `/ai/chat` | Interactive Q&A about a customer review (`review`, `question`) |

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
     -H "Content-Type: application/json" \
     -d '{"review": "The sound is great but the battery dies fast.", "model": "best_model"}'
```

---

## 🧠 Training & Evaluation Scripts

To retrain models, evaluate on `data/processed/test.csv`, or log runs to `mlflow.db`:

```powershell
# Train Logistic Regression, Multinomial NB, and Linear SVC
python -m src.models.train_model

# Evaluate best model & generate artifacts/evaluation_report.json + confusion_matrix.png
python -m src.evaluation.evaluate_model

# Log model runs to MLflow (mlflow.db)
python -m src.models.log_mlflow

# Run aspect extraction across test.csv -> artifacts/aspect_analysis.csv
python -m src.features.analyze_dataset
```

---

## 🧪 Testing

Run the full test suite from the project root:

```powershell
python -m pytest -v
```

Latest verified result: **17 passed** (`tests/test_api.py`, `tests/test_aspect_extraction.py`, `tests/test_bulk_and_pipeline.py`).

---

## 📁 Repository Structure

```text
review-intelligence-nlp-main/
│
├── start_project.bat              # Windows one-click launcher (calls start.bat)
├── start.bat                      # Starts FastAPI + MLflow + Streamlit + opens browser
├── start_mlflow.bat               # Standalone Windows MLflow UI launcher
├── start.sh                       # Linux / WSL / macOS launcher (Docker or native Python)
├── setup_ubuntu.sh                # Ubuntu environment setup script
├── docker-compose.yml             # 5-service stack: api, dashboard, mlflow, prometheus, grafana
├── Dockerfile                     # FastAPI service image
├── Dockerfile.dashboard           # Streamlit dashboard image
├── Dockerfile.mlflow              # MLflow tracking server image
├── prometheus.yml                 # Prometheus scrape configuration
├── requirements.txt               # Full Python dependencies
├── requirements-api.txt           # Minimal API dependencies
├── .env.example                   # Environment & optional API key template
├── mlflow.db                      # SQLite database for MLflow experiment tracking
├── README.md                      # Project documentation & running guide
├── PROJECT_GUIDE.md               # Detailed architecture & walkthrough
│
├── api/
│   └── main.py                    # FastAPI application & endpoints
│
├── dashboard/
│   └── app.py                     # Streamlit Web Dashboard
│
├── configs/
│   └── config.yaml                # Project, data, and TF-IDF/model settings
│
├── monitoring/
│   └── grafana/provisioning/      # Grafana datasources & API monitoring dashboard JSON
│
├── src/
│   ├── data/
│   │   ├── generate_dataset.py
│   │   ├── prepare_data.py
│   │   └── validate_data.py
│   ├── evaluation/
│   │   └── evaluate_model.py
│   ├── features/
│   │   ├── nlp_pipeline.py        # Lazy-loaded NLP pipeline + vectorized batch ML inference
│   │   ├── ai_predictor.py        # AI Review Intelligence Engine & Q&A agent
│   │   ├── aspect_extraction.py   # Clause-based aspect extraction & lexicon sentiment
│   │   └── analyze_dataset.py     # Dataset aspect analysis script
│   └── models/
│       ├── train_model.py         # Trains Logistic Regression, Linear SVC, Multinomial NB
│       └── log_mlflow.py          # Logs runs & metrics to MLflow
│
├── artifacts/                     # Trained .joblib models, reports, confusion matrix, comparison CSV
├── data/
│   ├── raw/                       # price_cleaned_file.csv
│   └── processed/                 # train.csv and test.csv
└── tests/
    ├── test_api.py                # FastAPI endpoint tests
    ├── test_aspect_extraction.py  # Aspect extraction unit tests
    └── test_bulk_and_pipeline.py  # Vectorized ensemble & Streamlit dashboard bulk tests
```
