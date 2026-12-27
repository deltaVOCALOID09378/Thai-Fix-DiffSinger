@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : run_quickinference.bat
REM 3. Version     : v1.1
REM 4. Target Path : DiffSinger\run_quickinference.bat
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by OpenVPI / DiffSinger Project
REM 6. Purpose     : Launch DiffSinger quick inference UI via isolated runtime.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%SCRIPT_DIR%\logs\run_quickinference.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running run_quickinference.bat (v1.1)

set "PYTHONHOME="
set "PYTHONPATH=%SCRIPT_DIR%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_EXE="
for %%P in ("%SCRIPT_DIR%\..\runtime\python.exe") do if exist "%%~fP" set "PY_EXE=%%~fP"
if not defined PY_EXE if exist "%SCRIPT_DIR%\runtime\python.exe" set "PY_EXE=%SCRIPT_DIR%\runtime\python.exe"
if not defined PY_EXE if exist "%SCRIPT_DIR%\miniconda\python.exe" set "PY_EXE=%SCRIPT_DIR%\miniconda\python.exe"
if not defined PY_EXE set "PY_EXE=python"

"%PY_EXE%" "%SCRIPT_DIR%\quickinference.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
>>"%LOG_FILE%" echo [END] %date% %time% - Exited with code %EXIT_CODE%

pause
endlocal & exit /b %EXIT_CODE%
