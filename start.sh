#!/bin/bash
# ==============================================================================
# Startup Script for Customer Review Intelligence System (Ubuntu / WSL / Linux)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "======================================================="
echo "   Review Intelligence System - Starting Application"
echo "======================================================="

# Check if Docker is available and running
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "[MODE] Docker Engine detected and active."
    echo "[INFO] Starting all services via Docker Compose..."
    echo "       (FastAPI, Streamlit, MLflow, Prometheus, Grafana)"
    
    docker compose up -d --build
    
    echo ""
    echo "======================================================="
    echo " All Containerized Services are Running!"
    echo "======================================================="
    echo " [1] Streamlit Dashboard : http://localhost:8501"
    echo " [2] FastAPI Swagger Docs: http://localhost:8000/docs"
    echo " [3] MLflow Tracking UI  : http://localhost:5000"
    echo " [4] Prometheus Metrics  : http://localhost:9090"
    echo " [5] Grafana Dashboard   : http://localhost:3000"
    echo "======================================================="
    echo "To view container status: docker compose ps"
    echo "To stop all services:     docker compose down"
    exit 0
fi

# Fallback: Native Python Mode
echo "[MODE] Docker is not running. Starting in Native Python Mode..."

# Activate virtual environment if present
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
fi

PYTHON_CMD="python3"
if ! command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python"
fi

# Check for required python
if ! command -v $PYTHON_CMD >/dev/null 2>&1; then
    echo "[ERROR] Python 3 was not found. Please run ./setup_ubuntu.sh first."
    exit 1
fi

PIDS=()

cleanup() {
    echo ""
    echo "[INFO] Stopping all native background services..."
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" >/dev/null 2>&1; then
            kill "$pid" 2>/dev/null
        fi
    done
    echo "[INFO] All services stopped."
    exit 0
}

trap cleanup SIGINT SIGTERM EXIT

# 1. Start FastAPI Backend
echo "[1/3] Starting FastAPI backend on port 8000..."
$PYTHON_CMD -m uvicorn api.main:app --host 0.0.0.0 --port 8000 &
PIDS+=($!)
sleep 1

# 2. Start MLflow Server
echo "[2/3] Starting MLflow Tracking Server on port 5000..."
$PYTHON_CMD -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 0.0.0.0 &
PIDS+=($!)
sleep 1

# 3. Start Streamlit Dashboard
echo "[3/3] Starting Streamlit Dashboard on port 8501..."
echo ""
echo "======================================================="
echo " Review Intelligence System - All Native Services Ready"
echo "======================================================="
echo " [1] Streamlit Dashboard : http://localhost:8501"
echo " [2] FastAPI Swagger Docs: http://localhost:8000/docs"
echo " [3] MLflow Tracking UI  : http://localhost:5000"
echo "======================================================="
echo "Press Ctrl+C anytime to stop all services."
echo "======================================================="

$PYTHON_CMD -m streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
