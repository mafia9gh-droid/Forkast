@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
where ollama >nul 2>&1
if not errorlevel 1 (
  ollama list >nul 2>&1
  if errorlevel 1 start "Forkast Ollama" ollama serve
)
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
pause
