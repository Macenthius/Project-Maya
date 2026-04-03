@echo off
REM run_tests.bat — Run the full Maya Core test suite
REM
REM Run from project root: run_tests.bat
REM Or from maya_core/: python -m pytest tests/ -v --tb=short

cd /d "%~dp0"
echo ============================================================
echo  Maya Core — Test Suite
echo ============================================================
echo.

python -m pytest tests/ -v --tb=short 2>&1 | tee pytest_results.txt

echo.
echo Results saved to maya_core\pytest_results.txt
pause
