@echo off
echo ============================================
echo   KAIN AI - Customer Setup Installer
echo ============================================
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10-3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo Creating Python virtual environment in venv\ ...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo Upgrading pip and installing required packages from requirements.txt ...
call "venv\Scripts\python.exe" -m pip install --upgrade pip
call "venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Setup Complete!
echo ============================================
if not exist "kain_100m_checkpoint.pt" (
    echo [NOTE] kain_100m_checkpoint.pt was not found in this folder.
    echo Copy your kain_100m_checkpoint.pt file here before launching chat,
    echo or see CUSTOMER_SETUP_GUIDE.md Option B to train locally.
) else (
    echo [OK] Found kain_100m_checkpoint.pt!
    echo You can now double-click launch_kain_chat.bat to start chatting.
)
echo.
pause
