@echo off
cd /d "%~dp0"
set "PATH=%CD%\venv\Library\bin;%CD%\venv\Scripts;%PATH%"
start "" "venv\Scripts\pythonw.exe" "kain_chat_window.py"
