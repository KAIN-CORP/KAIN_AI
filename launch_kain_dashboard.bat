@echo off
cd /d "%~dp0"
set "PATH=%~dp0venv\Library\bin;%~dp0venv\Scripts;%PATH%"
"%~dp0venv\Scripts\python.exe" kain_dashboard.py --open
if errorlevel 1 pause
