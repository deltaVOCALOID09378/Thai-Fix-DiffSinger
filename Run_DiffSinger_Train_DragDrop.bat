@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : Run_DiffSinger_Train_DragDrop.bat
REM 3. Version     : v4.1.0
REM 4. Target Path : DiffSinger\Run_DiffSinger_Train_DragDrop.bat
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by OpenVPI / DiffSinger Project
REM 6. Purpose     : Whole-folder drag-and-drop batch DiffSinger trainer with
REM                  automatic local path resolution and real-time persistent log.
REM ==============================================================================

setlocal EnableExtensions EnableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%SCRIPT_DIR%\logs\Run_DiffSinger_Train_DragDrop.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Run_DiffSinger_Train_DragDrop.bat (v4.1.0)

title DELTA SYNTH - DiffSinger Folder and Config Training Launcher v4.1.0

set "PYTHONHOME="
set "PYTHONPATH=%SCRIPT_DIR%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0"
set "no_proxy=localhost,127.0.0.1,0.0.0.0"

set "PYTHON_EXE="
for %%P in ("%SCRIPT_DIR%\..\runtime\python.exe") do (
    if exist "%%~fP" set "PYTHON_EXE=%%~fP"
)
if not defined PYTHON_EXE (
    if exist "%SCRIPT_DIR%\runtime\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%\runtime\python.exe"
    ) else (
        set "PYTHON_EXE=python"
    )
)

:MAIN_LOOP
cls
echo ==============================================================================
echo   DELTA SYNTH - DiffSinger Whole-Folder ^& Config Trainer [v4.1.0]
echo   Python Runtime : "%PYTHON_EXE%"
echo ==============================================================================
echo.

set "TARGET_INPUT=%~1"
if not defined TARGET_INPUT goto :PROMPT_INPUT
goto :PROCESS_INPUT

:PROMPT_INPUT
echo [INFO] Drag and drop a FOLDER containing config .yaml files ^(batch mode^)
echo        or a single config.yaml here, then press Enter [type EXIT to quit]:
set /p "TARGET_INPUT=> "

:PROCESS_INPUT
if not defined TARGET_INPUT goto :MAIN_LOOP

REM Strip surrounding double quotes safely before any IF comparisons
set "TARGET_INPUT=!TARGET_INPUT:"=!"
if not defined TARGET_INPUT goto :MAIN_LOOP
if /i "!TARGET_INPUT!"=="EXIT" goto :END_SCRIPT

if not exist "!TARGET_INPUT!" (
    echo.
    echo [ERROR] Target path does not exist: "!TARGET_INPUT!"
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Target path missing: "!TARGET_INPUT!"
    if not "%~1"=="" shift
    pause
    goto :MAIN_LOOP
)

if not exist "%SCRIPT_DIR%\scripts\train_folder_batch.py" (
    echo.
    echo [ERROR] Missing helper script: "%SCRIPT_DIR%\scripts\train_folder_batch.py"
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Missing scripts\train_folder_batch.py
    if not "%~1"=="" shift
    pause
    goto :MAIN_LOOP
)

echo.
echo [STATUS] Target : "!TARGET_INPUT!"
echo [STATUS] Scanning configs and resolving real local paths before training...
echo.
>>"%LOG_FILE%" echo [TRAIN] %date% %time% - Target: "!TARGET_INPUT!"

"%PYTHON_EXE%" "%SCRIPT_DIR%\scripts\train_folder_batch.py" "!TARGET_INPUT!"
set "EXIT_CODE=!ERRORLEVEL!"
>>"%LOG_FILE%" echo [RESULT] %date% %time% - Exited with code !EXIT_CODE!

echo.
if "!EXIT_CODE!"=="0" (
    echo [DONE] All queued training tasks completed with Exit Code 0.
) else (
    echo [WARN] Training exited with Code !EXIT_CODE!. Check messages above.
)

REM Support processing multiple dragged folders sequentially
if not "%~1"=="" shift
if not "%~1"=="" (
    echo.
    echo [INFO] Moving to next queued target: "%~1"
    timeout /t 2 >nul
    goto :MAIN_LOOP
)

echo.
echo [READY] Press any key to load another folder/config or close the window...
pause >nul
goto :MAIN_LOOP

:END_SCRIPT
>>"%LOG_FILE%" echo [END] %date% %time% - Session closed.
endlocal
exit /b 0
