@echo off
cd /d "%~dp0"
echo Starting FastAPI backend...
start "FastAPI Backend" cmd /k "uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
echo Starting Streamlit frontend...
start "Streamlit UI" cmd /k "streamlit run frontend\streamlit_app.py"
echo Both servers are starting. Check the two new terminal windows.
pause
