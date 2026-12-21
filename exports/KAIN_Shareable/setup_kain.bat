@echo off
title KAIN One-Click Setup
cd /d "%~dp0"
echo.
echo ==========================================
echo   KAIN AI - First-Time Laptop Setup
echo ==========================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ is required. Install from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment...
    python -m venv venv
)

echo [2/4] Installing PyTorch & base dependencies...
"venv\Scripts\python.exe" -m pip install --upgrade pip
"venv\Scripts\python.exe" -m pip install -r requirements.txt

echo [3/4] Installing desktop overlay, voice, camera, and browser tools...
"venv\Scripts\python.exe" -m pip install pywebview pycaw comtypes psutil SpeechRecognition pygetwindow playwright pyautogui sounddevice opencv-python

echo [4/4] Installing internal Playwright browser...
"venv\Scripts\python.exe" -m playwright install chromium

echo Creating Desktop shortcut...
"venv\Scripts\python.exe" -c "import os, pathlib, win32com.client; sh=win32com.client.Dispatch('WScript.Shell'); desk=pathlib.Path(os.path.expandvars(r'%%USERPROFILE%%\Desktop')); sc=sh.CreateShortCut(str(desk / 'KAIN.lnk')); sc.TargetPath=r'%~dp0run_kain.bat'; sc.WorkingDirectory=r'%~dp0'; sc.save()" 2>nul

echo.
echo Setup complete! Launching KAIN...
call "%~dp0run_kain.bat"
