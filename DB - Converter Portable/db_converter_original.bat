:: ==============================================================================
:: 1. Date: 05/11/2569 BE (05 November 2026 CE)
:: 2. File: DB - Converter Portable\db_converter_original.bat
:: 3. Version: 1.2
:: 4. Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine [ Original by DELTA SYNTH ]
:: 5. File Path: DB - Converter Portable\db_converter_original.bat
:: 6. Details: 100% English original DB Converter launcher with execution logging and dynamic Python runtime locator.
:: ==============================================================================
@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs"
set "LOG_FILE=%SCRIPT_DIR%\logs\db_converter_original.log"
echo ============================================================================== >> "%LOG_FILE%"
echo [%DATE% %TIME%] Starting db_converter_original.bat v1.2 >> "%LOG_FILE%"
echo ============================================================================== >> "%LOG_FILE%"

if exist "set_env.bat" call set_env.bat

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

if exist "datasets_preprocess.py" (
    "%PY_EXE%" datasets_preprocess.py %*
    set "EXIT_CODE=%ERRORLEVEL%"
) else (
    echo [ERROR] datasets_preprocess.py not found in "%SCRIPT_DIR%".
    echo [%DATE% %TIME%] [ERROR] datasets_preprocess.py not found >> "%LOG_FILE%"
    set "EXIT_CODE=1"
)

echo [%DATE% %TIME%] db_converter_original.bat exited with code %EXIT_CODE% >> "%LOG_FILE%"
exit /b %EXIT_CODE%
