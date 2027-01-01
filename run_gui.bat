@echo off
:: ==============================================================================
:: File Name: run_gui.bat
:: Version: 1.2
:: Target Folder: root/
:: Purpose: Launch DiffSinger GUI with space-safe quoted Python resolution.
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

echo [INFO] Launching DiffSinger GUI using: "%PYTHON_PATH%"
"%PYTHON_PATH%" "check_update.py"
set "EXIT_CODE=%ERRORLEVEL%"

popd
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] GUI exited with code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%