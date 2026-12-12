@echo off
title BizAssist
cd /d "%~dp0"
call venv\Scripts\activate
echo Starting BizAssist on http://127.0.0.1:8000  (press Ctrl+C to stop)
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:8000"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
