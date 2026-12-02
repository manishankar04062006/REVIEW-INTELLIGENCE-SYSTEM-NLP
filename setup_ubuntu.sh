#!/bin/bash
# ==============================================================================
# Setup Script for Customer Review Intelligence System (Ubuntu / WSL)
# ==============================================================================

set -e

echo "======================================================="
echo " Customer Review Intelligence System - Ubuntu Setup"
echo "======================================================="

# Navigate to project directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[1/4] Checking system packages (python3, pip, venv)..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y python3 python3-pip python3-venv curl
fi

echo "[2/4] Setting up Python virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "Virtual environment created at .venv"
else
    echo "Virtual environment .venv already exists."
fi

# Activate virtual environment
source .venv/bin/activate

echo "[3/4] Installing Python dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[4/4] Pre-downloading NLTK datasets..."
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True)"

echo "Checking Docker availability in Ubuntu..."
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo " Docker is installed and running inside Ubuntu!"
else
    echo "â„¹ Docker is not running or WSL integration is not yet active in Docker Desktop."
    echo "  To enable Docker in Ubuntu:"
    echo "  1. Open Docker Desktop on Windows"
    echo "  2. Go to Settings -> Resources -> WSL Integration"
    echo "  3. Turn on integration for 'Ubuntu' and click Apply & Restart"
fi

echo ""
echo "======================================================="
echo " Setup Completed Successfully!"
echo "======================================================="
echo "To start the project in Ubuntu, simply run:"
echo "    ./start.sh"
echo "======================================================="
