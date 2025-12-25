# Flowmingo Predictive Hiring Analytics

AI-powered recruitment decision support system built with Streamlit.

## Quick Start

### Option 1: Using the Batch File (Windows - Easiest)
Double-click `run.bat` or run:
```powershell
.\run.bat
```

### Option 2: Using PowerShell Script
```powershell
.\run.ps1
```

### Option 3: Manual Commands

1. **Install dependencies:**
```powershell
python -m pip install -r requirements.txt
```

2. **Run the application:**
```powershell
python -m streamlit run app.py
```

3. **Access the app:**
Open your browser and go to: **http://localhost:8501**

## Requirements

- Python 3.11 or higher
- All dependencies listed in `requirements.txt`

## Available Scripts

If you have npm installed, you can use:
- `npm run install-deps` - Install Python dependencies
- `npm start` - Run the Streamlit app
- `npm run check` - Check if dependencies are installed

## Troubleshooting

- **Python not found**: Make sure Python is installed and added to PATH
- **pip not found**: Use `python -m pip` instead of `pip`
- **Port already in use**: Run with a different port: `python -m streamlit run app.py --server.port 8502`

## Features

- 📊 Dashboard Overview
- 👤 Candidate Predictions
- 🔔 High-Potential Alerts
- 📈 Model Performance Analysis
- 🏢 Department Insights
- 📊 Recruiter Tracking
- 🤖 AI Video Interviewer
- 🎥 Live Interview Conductor

