@echo off
title MLflow Tracking Server
cd /d "%~dp0"
set PYTHON_EXE=python

echo ===================================================
echo Starting MLflow Tracking Server
echo Tracking Database : sqlite:///mlflow.db
echo Artifact Location : mlruns/
echo Web UI URL        : http://127.0.0.1:5000
echo Experiment Link   : http://127.0.0.1:5000/#/experiments/1
echo ===================================================

%PYTHON_EXE% -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 127.0.0.1
pause
