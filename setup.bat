@echo off
REM setup.bat — First-time Maya environment setup
REM Run from project root: setup.bat
REM
REM Does:
REM   1. Checks system prerequisites (Python, CUDA, Rust, Node.js, eSpeak-NG)
REM   2. pip install Python dependencies
REM   3. Builds the Rust audio extension (maturin develop)
REM   4. Downloads model files
REM   5. Initialises Git repository

setlocal
cd /d "%~dp0"

echo ============================================================
echo  Maya — First-Time Setup
echo ============================================================
echo.

REM ============================================================
REM  PREREQUISITE CHECKS
REM  Fail fast on missing hard requirements so the user gets a
REM  clear error message instead of a cryptic build failure later.
REM ============================================================

echo Checking system prerequisites...
echo.

REM --- Python (3.10+) ---
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found.
    echo Install Python 3.10 or newer from https://python.org
    echo Make sure to tick "Add Python to PATH" during installation.
    pause
    exit /b 1
)
for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYTHON_VER=%%v
echo   [OK] Python %PYTHON_VER%

REM --- NVIDIA GPU driver (nvidia-smi must be on PATH) ---
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo ERROR: nvidia-smi not found. An NVIDIA GPU with installed drivers is required.
    echo Install NVIDIA drivers from https://www.nvidia.com/drivers
    echo CUDA 12.1 or newer is recommended to match the prebuilt torch wheels.
    pause
    exit /b 1
)
for /f "tokens=9" %%v in ('nvidia-smi --query-gpu=driver_version --format=csv^,noheader 2^>nul') do set GPU_DRIVER=%%v
echo   [OK] NVIDIA driver detected

REM --- Rust / cargo (for maturin) ---
cargo --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Rust toolchain not found.
    echo Install from https://rustup.rs/ ^(run rustup-init.exe and follow prompts^)
    echo After installation, open a new terminal so cargo is on your PATH.
    pause
    exit /b 1
)
for /f "tokens=2" %%v in ('cargo --version 2^>^&1') do set CARGO_VER=%%v
echo   [OK] cargo %CARGO_VER%

REM --- Node.js (for Vite / React frontend) ---
node --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js not found.
    echo Install the LTS release from https://nodejs.org/
    pause
    exit /b 1
)
for /f %%v in ('node --version 2^>^&1') do set NODE_VER=%%v
echo   [OK] Node.js %NODE_VER%

REM --- eSpeak-NG (runtime dependency of Kokoro TTS) ---
REM This is a warning, not a hard failure — it may be installed but not on PATH.
where espeak-ng >nul 2>&1
if errorlevel 1 (
    echo   [WARN] eSpeak-NG not found on PATH.
    echo          Kokoro TTS will fail at runtime without it.
    echo          Install from https://github.com/espeak-ng/espeak-ng/releases
    echo          and add the install directory to your PATH.
    echo.
    echo   Press any key to continue anyway, or Ctrl+C to abort.
    pause >nul
) else (
    echo   [OK] eSpeak-NG found
)

echo.
echo All required prerequisites satisfied.
echo.

REM ============================================================
REM  Step 1: Python Virtual Environment
REM ============================================================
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
    echo ERROR: pip install failed. Check maya_core\requirements.txt and try again.
    pause
    exit /b 1
)
echo.

REM ============================================================
REM  Step 2: llama-cpp-python with CUDA
REM  Try the prebuilt CUDA 12.1 wheel first (fastest). Fall back
REM  to a local CUDA build if the prebuilt wheel is unavailable.
REM ============================================================
echo [2/4] Installing llama-cpp-python with CUDA support...
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
if errorlevel 1 (
    echo   Prebuilt CUDA 12.1 wheel unavailable. Falling back to local CUDA build...
    echo   This may take several minutes.
    set CMAKE_ARGS=-DGGML_CUDA=on
    pip install llama-cpp-python --no-cache-dir
    if errorlevel 1 (
        echo ERROR: llama-cpp-python failed to install.
        echo Manual instructions: https://github.com/abetlen/llama-cpp-python
        echo Common fix: ensure CUDA toolkit is installed and CUDA_PATH is set.
        pause
        exit /b 1
    )
)
echo.

REM ============================================================
REM  Step 3: Build Rust audio extension
REM ============================================================
echo [3/4] Building Rust audio extension (maya_audio)...
cd maya_audio
maturin develop --release
if errorlevel 1 (
    echo WARNING: maturin build failed. Speaker playback will not work.
    echo Ensure the Rust toolchain is installed and up to date: rustup update
)
cd ..
echo.

REM ============================================================
REM  Step 4: Download models
REM ============================================================
echo [4/4] Downloading model files (~5 GB total)...
python maya_core\scripts\download_model.py
echo.

REM ============================================================
REM  Step 5: Git init
REM ============================================================
echo [5/5] Initialising Git repository...
git init
git add -A
git commit -m "feat: initial commit - Maya pipeline (STT+LLM+TTS)"
echo.

echo ============================================================
echo  Setup complete! Start Maya with: start_maya.bat
echo ============================================================
pause
