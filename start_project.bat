@echo off
title Review Intelligence NLP - Project Launcher
cd /d "%~dp0"
cls
call "%~dp0start.bat"
if errorlevel 1 (
    echo.
    echo [ERROR] Launcher encountered an unexpected issue.
    pause
)
