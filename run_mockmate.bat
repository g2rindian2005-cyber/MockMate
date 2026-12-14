@echo off
title MockMate - Phase 3 AI Interview
cd /d %~dp0
echo ============================================
echo   MockMate - Interview from Your Resume
echo   Phase 3: AI Interview with Priya
echo ============================================
echo.
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is not installed or not in PATH.
  echo Install Python from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add Python to PATH" during install.
  pause
  exit /b 1
)
if not exist venv (
  echo First time setup: creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate.bat
echo Installing packages (first time may take 1-2 minutes)...
pip install -q -r requirements.txt
echo.
echo Starting MockMate at http://127.0.0.1:8000
echo Your browser will open automatically.
echo Press Ctrl+C in this window to stop.
echo.
start "" http://127.0.0.1:8000
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
