@echo off
setlocal
cd /d "%~dp0"
if not exist app.py goto fail
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install -r requirements-portable.txt || goto fail
"%PY%" -c "from ultralytics import YOLO; YOLO('yolo11s.pt')" || goto fail
where ollama >nul 2>&1 || goto ollama_missing
ollama pull llama3.2:3b || goto fail
echo Setup complete. Double-click run.bat.
pause
exit /b 0
:ollama_missing
echo Install Ollama from https://ollama.com/download, reopen this file and retry.
pause
exit /b 1
:fail
echo Setup failed. Check the error above. Python 3.12 and internet access are required.
pause
exit /b 1
