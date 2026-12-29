@echo off
rem CropPilot launcher — runs API + UI in this terminal window (Ctrl+C to stop both)
cd /d "%~dp0"
set CROPPLOT_AUTOSTART=1

start "CropPilot API" /min .venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --log-level warning

timeout /t 6 /nobreak >nul
echo Starting UI... http://localhost:8501
.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py --server.port 8501
