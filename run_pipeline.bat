@echo off
:: ==============================================================================
:: File Name: run_pipeline.bat
:: Version: 1.2
:: Target Folder: root/
:: Purpose: DiffSinger 1-Click Auto Pipeline launcher (Binarize + Train + Export) with space-safe paths.
:: Credits: Made And Checked By DELTA SYNTH & All Agentic AI
:: Original by: DELTA SYNTH
:: ==============================================================================
setlocal
pushd "%~dp0"

title DELTA SYNTH - DiffSinger Auto Pipeline
color 0B

echo ========================================================
echo      DiffSinger 1-Click Pipeline (Binarize + Train + Export)
echo      Made And Checked By DELTA SYNTH ^& All Agentic AI
echo ========================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating Virtual Environment...
    call ".venv\Scripts\activate.bat"
)

set /p EXP_NAME="[INPUT] Please enter the Experiment Name: "
if "%EXP_NAME%"=="" (
    echo [ERROR] Experiment Name not provided. Aborting operation.
    popd
    pause
    exit /b 1
)

set "CONFIG_PATH=configs\variance.yaml"
if not "%~1"=="" set "CONFIG_PATH=%~1"
set /p CONFIG_PATH_INP="[INPUT] Enter Config File path [Press Enter to use: %CONFIG_PATH%]: "
if not "%CONFIG_PATH_INP%"=="" set "CONFIG_PATH=%CONFIG_PATH_INP%"

:: ------------------------------------------
:: DELTA SYNTH Standard Python Path Locator
:: ------------------------------------------
set "PYTHON_PATH=%~dp0runtime\python.exe"
if not exist "%PYTHON_PATH%" if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_PATH=%~dp0.venv\Scripts\python.exe"
)
if not exist "%PYTHON_PATH%" if exist "%~dp0miniconda\python.exe" (
    set "PYTHON_PATH=%~dp0miniconda\python.exe"
)
if not exist "%PYTHON_PATH%" (
    set "PYTHON_PATH=python"
)

echo.
echo [INFO] Starting Auto Pipeline process...
echo [INFO] Using Python at: "%PYTHON_PATH%"
echo [INFO] Config File: "%CONFIG_PATH%"
echo [INFO] Target Experiment: "%EXP_NAME%"
echo.

"%PYTHON_PATH%" "auto_pipeline.py" --config "%CONFIG_PATH%" --exp_name "%EXP_NAME%"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [INFO] Auto Pipeline process completed successfully.
) else (
    echo [ERROR] Auto Pipeline process exited with code %EXIT_CODE%.
)

popd
pause
exit /b %EXIT_CODE%