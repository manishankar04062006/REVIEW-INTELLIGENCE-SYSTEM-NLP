@echo off
title Review Intelligence System - Startup Launcher
setlocal enabledelayedexpansion
cd /d "%~dp0"

cls
echo =====================================================================
echo       CUSTOMER REVIEW INTELLIGENCE SYSTEM - NLP + AI + MLOps
echo =====================================================================
echo.

set "PYTHON_EXE=python"
%PYTHON_EXE% --version >nul 2>&1
if errorlevel 1 (
    py --version >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=py"
    ) else (
        python3 --version >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=python3"
        ) else (
            echo [ERROR] Python was not found in your system PATH!
            echo Please install Python 3.10+ from https://www.python.org/
            echo and check the box 'Add Python to PATH' during installation.
            echo.
            pause
            exit /b 1
        )
    )
)

echo [1/3] Environment Verified:
for /f "tokens=*" %%v in ('%PYTHON_EXE% --version 2^>^&1') do echo       Found %%v
echo.

echo [2/3] Checking background services...

%PYTHON_EXE% -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 8000)))" >nul 2>&1
if errorlevel 1 (
    echo       - Starting FastAPI Backend on http://127.0.0.1:8000...
    start "FastAPI Backend (Port 8000)" /min cmd /c "%PYTHON_EXE% -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
) else (
    echo       - FastAPI Backend is already running on port 8000.
)

%PYTHON_EXE% -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 5000)))" >nul 2>&1
if errorlevel 1 (
    echo       - Starting MLflow Tracking Server on http://127.0.0.1:5000...
    start "MLflow Tracking Server (Port 5000)" /min cmd /c "%PYTHON_EXE% -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 127.0.0.1"
) else (
    echo       - MLflow Tracking Server is already running on port 5000.
)

echo.
echo [3/3] Launching ReviewIQ Streamlit Application...
echo       Opening browser at: http://localhost:8501
echo.

ping -n 2 127.0.0.1 >nul
start "" "http://localhost:8501"

echo =====================================================================
echo   ALL SERVICES ARE ACTIVE:
echo     [1] Streamlit Web Dashboard: http://localhost:8501
echo     [2] FastAPI Swagger Docs   : http://localhost:8000/docs
echo     [3] MLflow Model Registry  : http://localhost:5000
echo =====================================================================
echo   Keep this terminal window open while using the application.
echo   To stop the application, press Ctrl+C in this window.
echo =====================================================================
echo.

%PYTHON_EXE% -m streamlit run dashboard\app.py --server.port 8501

echo.
echo Application stopped.
pause
exit /b 0
