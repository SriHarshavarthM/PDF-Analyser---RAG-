@echo off
title RAG PDF Analyzer - Setup and Launch
color 0A

echo.
echo  ============================================
echo   🔬 RAG PDF Analyzer - Setup and Launcher
echo  ============================================
echo.

:: ── Check Python ───────────────────────────────────────────
echo [1/4] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo  ❌ Python is not installed or not in PATH.
    echo     Please install Python 3.9+ from https://www.python.org/downloads/
    echo     Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)
python --version
echo       ✅ Python found!
echo.

:: ── Create Virtual Environment ─────────────────────────────
echo [2/4] Setting up virtual environment...
if not exist "venv" (
    echo       Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo  ❌ Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo       ✅ Virtual environment created!
) else (
    echo       ✅ Virtual environment already exists.
)
echo.

:: ── Activate venv and install dependencies ─────────────────
echo [3/4] Installing dependencies (this may take a few minutes on first run)...
call venv\Scripts\activate.bat

pip install -r requirements.txt --quiet
if %errorlevel% neq 0 (
    echo.
    echo  ❌ Failed to install dependencies.
    echo     Please check your internet connection and try again.
    pause
    exit /b 1
)
echo       ✅ All dependencies installed!
echo.

:: ── Launch the Application ─────────────────────────────────
echo [4/4] Launching RAG PDF Analyzer...
echo.
echo  ============================================
echo   🚀 App starting at http://localhost:7860
echo   📝 Press Ctrl+C to stop the server
echo  ============================================
echo.

python app.py

:: ── Cleanup on exit ────────────────────────────────────────
echo.
echo  Server stopped. Goodbye!
pause
