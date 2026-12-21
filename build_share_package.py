"""Build a clean, shareable KAIN package + one-click setup_kain.bat for other Windows laptops.

Strips personal secrets (.env), biometric profiles (data/profiles/), logs,
venv, and huge 1GB checkpoints, then creates exports/KAIN_Shareable.zip.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGE_DIR = ROOT / "exports" / "KAIN_Shareable"
ZIP_PATH = ROOT / "exports" / "KAIN_Shareable.zip"

INCLUDE_FILES = [
    "__init__.py",
    "core.py",
    "network.py",
    "tokenizer.py",
    "memory.py",
    "train.py",
    "streaming.py",
    "examiner.py",
    "tutor_bridge.py",
    "tutor_app.py",
    "overlay_app.py",
    "workspaces.py",
    "system_commands.py",
    "selftest_system.py",
    "training_loop.py",
    "sensory_control.py",
    "mobile_server.py",
    "export_mobile.py",
    "desktop_actions.py",
    "capability_policy.py",
    "training_lock.py",
    "candidate_workflow.py",
    "requirements.txt",
    "kain_checkpoint.pt",
    "README_KAIN_DESKTOP.md",
    "TEST_CHECKLIST.md",
]

INCLUDE_DIRS = ["overlay_ui", "mobile_ui", "safety"]

SETUP_BAT = r"""@echo off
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
"""

RUN_BAT = r"""@echo off
title KAIN Overlay
cd /d "%~dp0"
"venv\Scripts\python.exe" overlay_app.py
"""

MOBILE_BAT = r"""@echo off
title KAIN Mobile Companion Server
cd /d "%~dp0"
"venv\Scripts\python.exe" mobile_server.py
pause
"""


def build_package() -> dict:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    for name in INCLUDE_FILES:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, STAGE_DIR / name)
            copied += 1

    for dname in INCLUDE_DIRS:
        src_d = ROOT / dname
        if src_d.exists():
            shutil.copytree(src_d, STAGE_DIR / dname, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    (STAGE_DIR / "setup_kain.bat").write_text(SETUP_BAT, encoding="utf-8")
    (STAGE_DIR / "run_kain.bat").write_text(RUN_BAT, encoding="utf-8")
    (STAGE_DIR / "run_mobile_companion.bat").write_text(MOBILE_BAT, encoding="utf-8")
    (STAGE_DIR / ".env.example").write_text("KAIN_MOBILE_PIN=123456\nKAIN_MOBILE_PORT=8766\n", encoding="utf-8")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in STAGE_DIR.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(STAGE_DIR.parent))

    return {
        "ok": True,
        "stage_dir": str(STAGE_DIR),
        "zip_path": str(ZIP_PATH),
        "zip_mb": round(ZIP_PATH.stat().st_size / (1024 * 1024), 2),
        "files_copied": copied,
    }


if __name__ == "__main__":
    print(build_package())
