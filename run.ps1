# Flowmingo Predictive Hiring Analytics - Run Script
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Flowmingo Predictive Hiring Analytics" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python installation
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "ERROR: Python is not installed or not in PATH!" -ForegroundColor Red
    Write-Host "Please install Python 3.11 or higher from https://www.python.org/downloads/" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Checking dependencies..." -ForegroundColor Yellow
try {
    python -c "import streamlit; import pandas; import numpy; import plotly" 2>&1 | Out-Null
    Write-Host "All dependencies are installed." -ForegroundColor Green
} catch {
    Write-Host "Dependencies not found. Installing..." -ForegroundColor Yellow
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to install dependencies!" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "Dependencies installed successfully!" -ForegroundColor Green
}

Write-Host ""
Write-Host "Checking TTS dependencies..." -ForegroundColor Yellow
try {
    python -c "import gtts" 2>&1 | Out-Null
    Write-Host "TTS dependencies are installed." -ForegroundColor Green
} catch {
    Write-Host "Installing Text-to-Speech packages..." -ForegroundColor Yellow
    python -m pip install gTTS pyttsx3 SpeechRecognition
    Write-Host "TTS packages installed!" -ForegroundColor Green
}

Write-Host ""
Write-Host "Starting Streamlit application..." -ForegroundColor Yellow
Write-Host "The app will open in your browser at http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Start the Streamlit app
python -m streamlit run app.py

