@echo off
REM start_maya.bat — Start all Maya components
REM
REM Usage: Double-click or run from project root:
REM   start_maya.bat
REM
REM Starts:
REM   1. FastAPI backend (uvicorn via python -m)
REM   2. React frontend (Vite dev server)

setlocal

REM Resolve project root to the directory containing this script
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

echo ============================================================
echo  Maya — Starting Services
echo ============================================================

REM --- Backend ---
echo [1/2] Starting Maya Core (FastAPI + uvicorn)...
start "Maya Backend" cmd /k "cd /d %PROJECT_ROOT%maya_core && python src\main.py"

REM --- Wait a moment for the backend to bind its port ---
timeout /t 2 /nobreak >nul

REM --- Frontend ---
echo [2/2] Starting Maya UI (Vite dev server)...
start "Maya Frontend" cmd /k "cd /d %PROJECT_ROOT%maya_ui && npm run dev"

echo.
echo Services starting in separate windows.
echo   Backend:  http://localhost:8000
echo   Frontend: http://localhost:5173
echo.
echo Press any key to exit this launcher (services will keep running).
pause >nul
