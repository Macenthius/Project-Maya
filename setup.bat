@echo off
REM setup.bat — First-time Maya environment setup
REM Run from project root: setup.bat
REM
REM Does:
REM   1. pip install Python dependencies
REM   2. Builds the Rust audio extension (maturin develop)
REM   3. Downloads model files
REM   4. Initialises Git repository

setlocal
cd /d "%~dp0"

echo ============================================================
echo  Maya — First-Time Setup
echo ============================================================
echo.

REM --- Step 1: Python Virtual Environment ---
echo [1/4] Setting up Python dependencies...

if exist .venv (
    .venv\Scripts\python.exe --version >nul 2>&1
    if errorlevel 1 (
        echo Found broken virtual environment. Removing it...
        rmdir /s /q .venv
    )
)

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

pip install --upgrade pip
pip install -r maya_core\requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed. Check requirements.txt.
    pause
    exit /b 1
)
echo.

REM --- Step 2: llama-cpp-python with CUDA ---
echo [2/4] Installing llama-cpp-python with CUDA support...
echo NOTE: If this fails, install manually:
echo   set CMAKE_ARGS="-DGGML_CUDA=on"
echo   pip install llama-cpp-python --no-cache-dir
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
echo.

REM --- Step 3: Build Rust extension ---
echo [3/4] Building Rust audio extension (maya_audio)...
cd maya_audio
maturin develop --release
if errorlevel 1 (
    echo WARNING: maturin build failed. Speaker playback will be silenced.
    echo Install Rust toolchain from https://rustup.rs/ and retry.
)
cd ..
echo.

REM --- Step 4: Download models ---
echo [4/4] Downloading model files (~5 GB total)...
python maya_core\scripts\download_model.py
echo.

REM --- Step 5: Git init ---
echo [5/5] Initialising Git repository...
git init
git add -A
git commit -m "feat: initial commit - Maya pipeline (STT+LLM+TTS)"
echo.

echo ============================================================
echo  Setup complete! Start Maya with: start_maya.bat
echo ============================================================
pause
