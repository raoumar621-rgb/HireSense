@echo off
echo ========================================
echo Flowmingo Predictive Hiring Analytics
echo ========================================
echo.

:: Try to find Python using different methods
set PYTHON_CMD=

:: Method 1: Try py launcher (most reliable on Windows)
py --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=py
    goto :found_python
)

:: Method 2: Try python3
python3 --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3
    goto :found_python
)

:: Method 3: Try python directly
where python >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
    goto :found_python
)

:: No Python found
echo ERROR: Python is not installed or not in PATH!
echo.
echo Please do ONE of the following:
echo   1. Install Python from: https://www.python.org/downloads/
echo      (Make sure to check "Add Python to PATH" during install)
echo.
echo   2. Or disable Windows App Execution Aliases:
echo      Settings ^> Apps ^> Advanced app settings ^> App execution aliases
echo      Turn OFF "python.exe" and "python3.exe"
echo.
pause
exit /b 1

:found_python
echo Found Python: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

echo Checking dependencies...
%PYTHON_CMD% -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Dependencies not found. Installing...
    %PYTHON_CMD% -m pip install streamlit pandas numpy plotly scikit-learn matplotlib openpyxl reportlab
    if errorlevel 1 (
        echo ERROR: Failed to install dependencies!
        pause
        exit /b 1
    )
    echo Dependencies installed successfully!
) else (
    echo All dependencies are installed.
)

echo.
echo Checking TTS dependencies...
%PYTHON_CMD% -c "import gtts" 2>nul
if errorlevel 1 (
    echo Installing Text-to-Speech packages...
    %PYTHON_CMD% -m pip install gTTS pyttsx3 SpeechRecognition
    echo TTS packages installed!
) else (
    echo TTS dependencies are installed.
)

echo.
echo Starting Streamlit application...
echo The app will open in your browser at http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo.

%PYTHON_CMD% -m streamlit run app.py

pause
