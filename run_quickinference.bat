@echo off
:: ==============================================================================
:: File Name: run_quickinference.bat
:: Version: 1.2
:: Target Folder: root/
:: Purpose: Launch Quick Inference Studio with space-safe quoted Python resolution.
:: Credits: Made And Checked By DELTA SYNTH & All Agentic AI
:: Original by: DELTA SYNTH
:: ==============================================================================
setlocal
pushd "%~dp0"

set "PYTHON_PATH=%~dp0runtime\python.exe"
if not exist "%PYTHON_PATH%" if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_PATH=%~dp0.venv\Scripts\python.exe"
)
set "conda_python=%~dp0miniconda\python.exe"
if not exist "%PYTHON_PATH%" if exist "%conda_python%" (
    set "PYTHON_PATH=%conda_python%"
)
if not exist "%PYTHON_PATH%" (
    set "PYTHON_PATH=python"
)

echo [INFO] Launching Quick Inference Studio using: "%PYTHON_PATH%"
"%PYTHON_PATH%" "quickinference.py"
set "EXIT_CODE=%ERRORLEVEL%"

popd
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Quick Inference exited with code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%
