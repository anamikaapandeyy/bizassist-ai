@echo off
title BizAssist AI - Starting...
cd /d "%~dp0"
echo.
echo  ╔══════════════════════════════════════╗
echo  ║     BizAssist AI - Starting Up       ║
echo  ║     Please wait...                   ║
echo  ╚══════════════════════════════════════╝
echo.
call venv\Scripts\activate
echo  ✓ Virtual environment activated
echo  ✓ Starting server on http://127.0.0.1:8000
echo  ✓ Browser will open automatically
echo.
echo  Press Ctrl+C to stop the server
echo.
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause