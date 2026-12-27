@echo off
REM ==============================================================================
REM 1. Date     : 15/12/2569 BE (15 December 2026 CE)
REM 2. File     : Start_DiffSinger.bat
REM 3. Version  : 1.1
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
REM               Original by "openvpi/DiffSinger" & DELTA SYNTH
REM 5. Location : DiffSinger\Start_DiffSinger.bat
REM 6. Changes  :
REM    - v1.0: Initial DiffSinger 2.5.1 WebUI launcher with isolated runtime detection.
REM    - v1.1: Strict Role Separation (WebUI Launcher ONLY). Removed pip install logic;
REM            dependency install/check/recovery belongs exclusively to Install-File.bat
REM            and Install_Missing_Tools.bat. Normalized line endings to UTF-8 without BOM.
REM ==============================================================================

setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\Start_DiffSinger.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Start_DiffSinger.bat

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0,::1"
set "no_proxy=localhost,127.0.0.1,0.0.0.0,::1"
title DELTA SYNTH - DiffSinger 2.5.1 Unified Launcher (v1.1)
color 0A

REM Lock working directory to this batch script folder
cd /d "%~dp0"

set "DS_DIR=%~dp0"
if "%DS_DIR:~-1%"=="\" set "DS_DIR=%DS_DIR:~0,-1%"
for %%I in ("%DS_DIR%\..") do set "RVC_ROOT=%%~fI"

echo ==============================================================================
echo          DELTA SYNTH - DiffSinger 2.5.1 Studio Launcher (v1.1)
echo          WebUI Launcher Only ^| Dedicated Port 20320
echo ==============================================================================
echo [INF] DiffSinger Root : %DS_DIR%
echo [INF] Project Root    : %RVC_ROOT%

REM 1. Select isolated runtime\python.exe first
set "PYTHON_EXE="
if exist "%RVC_ROOT%\runtime\python.exe" (
    set "PYTHON_EXE=%RVC_ROOT%\runtime\python.exe"
    echo [INF] Selected isolated runtime: !PYTHON_EXE!
) else if exist "%DS_DIR%\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%DS_DIR%\.venv\Scripts\python.exe"
    echo [INF] Selected DiffSinger venv: !PYTHON_EXE!
) else (
    where python >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON_EXE=python"
        echo [WRN] Bundled runtime not found, falling back to system PATH Python
    ) else (
        color 0C
        echo [FTL] Action failed: No Python interpreter found. Suggested action: Run Install-File.bat or Install_Missing_Tools.bat.
        >>"%LOG_FILE%" echo [FATAL] %date% %time% - No Python interpreter found
        pause
        exit /b 1
    )
)

REM 2. Ensure logs directory exists
if not exist "%RVC_ROOT%\logs" mkdir "%RVC_ROOT%\logs" >nul 2>&1

REM 3. Launch DiffSinger WebUI on standard port 20320 (Launcher ONLY)
if exist "%DS_DIR%\app.py" (
    echo [INF] Starting DiffSinger WebUI at http://127.0.0.1:20320 ...
    >>"%LOG_FILE%" echo [LAUNCH] %date% %time% - Starting DiffSinger WebUI app.py
    set "DELTA_MAIN_PYTHON_EXE=%PYTHON_EXE%"
    "%PYTHON_EXE%" -u "%DS_DIR%\app.py" %*
    set "EXIT_CODE=!errorlevel!"
    >>"%LOG_FILE%" echo [EXIT] %date% %time% - Exited with code !EXIT_CODE!
) else (
    color 0C
    echo [FTL] Action failed: app.py not found in %DS_DIR%. Suggested action: Restore app.py into DiffSinger folder.
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing app.py
    pause
    exit /b 1
)

echo.
echo [INF] DiffSinger session closed with code !EXIT_CODE!.
if not "!EXIT_CODE!"=="0" (
    echo [HINT] If any library or tool is missing, run Install-File.bat or Install_Missing_Tools.bat first.
)
pause
exit /b !EXIT_CODE!
