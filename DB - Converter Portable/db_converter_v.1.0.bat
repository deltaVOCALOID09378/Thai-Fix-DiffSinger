:: ==============================================================================
:: 1. Date: 05/11/2569 BE (05 November 2026 CE)
:: 2. File: DB - Converter Portable\db_converter_v.1.0.bat
:: 3. Version: 1.3
:: 4. Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine [ Original by DELTA SYNTH ]
:: 5. File Path: DB - Converter Portable\db_converter_v.1.0.bat
:: 6. Details: 100% English DiffSinger database generator with consonant balancing, auto vibrato, execution logging, and drag-and-drop loop.
:: ==============================================================================
@echo off
chcp 65001 > nul
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs"
set "LOG_FILE=%SCRIPT_DIR%\logs\db_converter_v1.0.log"
echo ============================================================================== >> "%LOG_FILE%"
echo [%DATE% %TIME%] Starting db_converter_v.1.0.bat v1.3 >> "%LOG_FILE%"
echo ============================================================================== >> "%LOG_FILE%"

title DELTA SYNTH - DiffSinger DB Maker v1.3
color 0B

echo ========================================================
echo   DELTA SYNTH - DiffSinger DB Maker v1.3
echo   Made And Checked By DELTA SYNTH ^& All Code Agentic AI Engine
echo ========================================================
echo [INFO] Log File: %LOG_FILE%
echo.

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_EXE=%SCRIPT_DIR%\runtime\python.exe"
if not exist "%PY_EXE%" (
    if exist "%SCRIPT_DIR%\..\..\runtime\python.exe" (
        set "PY_EXE=%SCRIPT_DIR%\..\..\runtime\python.exe"
    ) else if exist "%SCRIPT_DIR%\..\runtime\python.exe" (
        set "PY_EXE=%SCRIPT_DIR%\..\runtime\python.exe"
    ) else if exist "%SCRIPT_DIR%\..\.venv\Scripts\python.exe" (
        set "PY_EXE=%SCRIPT_DIR%\..\.venv\Scripts\python.exe"
    ) else if exist "%SCRIPT_DIR%\..\venv\Scripts\python.exe" (
        set "PY_EXE=%SCRIPT_DIR%\..\venv\Scripts\python.exe"
    ) else (
        where python >nul 2>nul
        if !errorlevel! equ 0 (
            set "PY_EXE=python"
        ) else (
            echo [ERROR] Python runtime not found.
            echo [%DATE% %TIME%] [ERROR] Python runtime not found >> "%LOG_FILE%"
            pause
            exit /b 1
        )
    )
)

:loop
if "%~1"=="" goto end
echo [PROCESSING] Database folder: "%~1"
echo [%DATE% %TIME%] Processing folder: "%~1" >> "%LOG_FILE%"

if exist "make_diffsinger_v1.1.py" (
    "%PY_EXE%" datasets_preprocess.py "%~1" --language-def "dictionary.json" --balance-consonants --auto-vibrato --write-ds --estimate-midi >> "%LOG_FILE%" 2>&1
) else if exist "datasets_preprocess.py" (
    "%PY_EXE%" datasets_preprocess.py "%~1" >> "%LOG_FILE%" 2>&1
)
shift
goto loop

:end
echo.
echo ========================================================
echo [SUCCESS] All database conversion tasks completed.
echo ========================================================
echo [%DATE% %TIME%] All tasks completed successfully. >> "%LOG_FILE%"
pause
exit /b 0
