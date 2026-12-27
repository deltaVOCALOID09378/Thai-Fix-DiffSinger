@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : run_pipeline.bat
REM 3. Version     : v1.1
REM 4. Target Path : DiffSinger\run_pipeline.bat
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by DELTA SYNTH
REM 6. Purpose     : DiffSinger 1-Click Auto Pipeline (Train + Export) with
REM                  isolated runtime lookup and persistent execution log.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%SCRIPT_DIR%\logs\run_pipeline.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running run_pipeline.bat (v1.1)

title DELTA SYNTH - DiffSinger Auto Pipeline (v1.1)
color 0B

set "PYTHONHOME="
set "PYTHONPATH=%SCRIPT_DIR%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo ========================================================
echo      DiffSinger 1-Click Pipeline ^(Train + Export^)
echo      Made And Checked By DELTA SYNTH ^& All Code Agentic AI Engine
echo ========================================================
echo.

set "EXP_NAME="
set /p "EXP_NAME=[INPUT] Please enter the Experiment Name: "
if "%EXP_NAME%"=="" (
    echo [ERROR] Experiment Name not provided. Aborting operation.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Missing Experiment Name
    pause
    endlocal & exit /b 1
)

set "CONFIG_PATH=configs\variance.yaml"
set "CONFIG_PATH_INP="
set /p "CONFIG_PATH_INP=[INPUT] Enter Config File path [Press Enter for default: %CONFIG_PATH%]: "
if not "%CONFIG_PATH_INP%"=="" set "CONFIG_PATH=%CONFIG_PATH_INP%"

set "PYTHON_PATH="
for %%P in ("%SCRIPT_DIR%\..\runtime\python.exe") do if exist "%%~fP" set "PYTHON_PATH=%%~fP"
if not defined PYTHON_PATH if exist "%SCRIPT_DIR%\runtime\python.exe" set "PYTHON_PATH=%SCRIPT_DIR%\runtime\python.exe"
if not defined PYTHON_PATH if exist "%SCRIPT_DIR%\.venv\Scripts\python.exe" set "PYTHON_PATH=%SCRIPT_DIR%\.venv\Scripts\python.exe"
if not defined PYTHON_PATH set "PYTHON_PATH=python"

echo.
echo [INFO] Starting Auto Pipeline process...
echo [INFO] Using Python at: "%PYTHON_PATH%"
echo [INFO] Target Experiment: "%EXP_NAME%"
echo.
>>"%LOG_FILE%" echo [LAUNCH] %date% %time% - Python="%PYTHON_PATH%" Config="%CONFIG_PATH%" Exp="%EXP_NAME%"

"%PYTHON_PATH%" "%SCRIPT_DIR%\auto_pipeline.py" --config "%CONFIG_PATH%" --exp_name "%EXP_NAME%"
set "EXIT_CODE=%ERRORLEVEL%"
>>"%LOG_FILE%" echo [END] %date% %time% - Exited with code %EXIT_CODE%

echo.
echo [INFO] Auto Pipeline process concluded with exit code %EXIT_CODE%.
pause
endlocal & exit /b %EXIT_CODE%
