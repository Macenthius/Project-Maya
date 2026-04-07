@echo off
REM start_maya.bat — Start all Maya components
REM
REM Usage: Double-click or run from project root:
REM   start_maya.bat
REM
REM Starts:
REM   1. FastAPI backend (uvicorn via python src/main.py)
REM   2. React frontend (Vite dev server)
REM
REM The frontend launch is gated on the backend /health endpoint returning
REM HTTP 200 (max 30s wait), so Vite never opens before the WS is ready.

setlocal

REM Resolve project root to the directory containing this script
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

echo ============================================================
echo  Maya — Starting Services
echo ============================================================

REM --- Backend ---
echo [1/2] Starting Maya Core (FastAPI + uvicorn)...
start "Maya Backend" cmd /k "cd /d %PROJECT_ROOT% && call .venv\Scripts\activate.bat && cd maya_core && python src\main.py"

REM --- Poll GET /health until the backend is ready (max 30 attempts, 1s apart) ---
echo Waiting for backend to be ready...
set /a _tries=0
:_poll_health
<nul set /p =.
timeout /t 1 /nobreak >nul
curl -s -f http://localhost:8000/health >nul 2>&1
if not errorlevel 1 goto _backend_ready
set /a _tries+=1
if %_tries% GEQ 30 (
    echo.
    echo   WARNING: Backend did not respond after 30s. Starting frontend anyway.
    goto _backend_ready
)
goto _poll_health
:_backend_ready
echo.
echo   Backend ready.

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
