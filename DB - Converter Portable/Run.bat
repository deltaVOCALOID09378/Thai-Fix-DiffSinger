:: ==============================================================================
:: 1. Date: 05/11/2569 BE (05 November 2026 CE)
:: 2. File: DB - Converter Portable\Run.bat
:: 3. Version: 1.3
:: 4. Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine [ Original by DELTA SYNTH ]
:: 5. File Path: DB - Converter Portable\Run.bat
:: 6. Details: 100% English DB Converter runner with CSV cleaning, dynamic Python runtime locator, and execution logging.
:: ==============================================================================
@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs"
set "LOG_FILE=%SCRIPT_DIR%\logs\Run_DB_Converter.log"
echo ============================================================================== >> "%LOG_FILE%"
echo [%DATE% %TIME%] Starting DB - Converter Portable\Run.bat v1.3 >> "%LOG_FILE%"
echo ============================================================================== >> "%LOG_FILE%"

title DELTA SYNTH - DB Converter Portable v1.3
color 0B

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

echo ==============================================================================
echo   DELTA SYNTH - DB Converter Portable Runner (v1.3)
echo   Made And Checked By DELTA SYNTH ^& All Code Agentic AI Engine
echo ==============================================================================
echo [INFO] Python Runtime: "%PY_EXE%"
echo [INFO] Log File      : %LOG_FILE%
echo.

if not "%~1"=="" goto process_dragged

:input_loop
echo.
echo ==============================================================================
echo   Please drag and drop a folder or file here, then press ENTER...
echo   (Or close this window to exit)
echo ==============================================================================
set "target="
set /p "target=Target Path: "

if not defined target goto input_loop
set "target=%target:"=%"
if not exist "%target%" (
    echo [ERROR] Target path does not exist: "%target%"
    goto input_loop
)

echo [PROCESSING] Converting dataset: "%target%"
echo [%DATE% %TIME%] Converting dataset: "%target%" >> "%LOG_FILE%"
if exist "datasets_preprocess.py" (
    "%PY_EXE%" datasets_preprocess.py "%target%" >> "%LOG_FILE%" 2>&1
)

echo [PROCESSING] Deduplicating CSV data...
if exist "clean_csv.py" (
    "%PY_EXE%" clean_csv.py "%target%" >> "%LOG_FILE%" 2>&1
)

echo.
echo [SUCCESS] Task completed. Ready for the next file.
goto input_loop

:process_dragged
if "%~1"=="" (
    echo.
    echo [SUCCESS] All dragged files have been successfully processed.
    goto input_loop
)

echo [PROCESSING] Converting dragged file: "%~1"
echo [%DATE% %TIME%] Converting dragged file: "%~1" >> "%LOG_FILE%"
if exist "datasets_preprocess.py" (
    "%PY_EXE%" datasets_preprocess.py "%~1" >> "%LOG_FILE%" 2>&1
)
if exist "clean_csv.py" (
    "%PY_EXE%" clean_csv.py "%~1" >> "%LOG_FILE%" 2>&1
)

shift
goto process_dragged
