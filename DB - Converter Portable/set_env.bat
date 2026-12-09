:: ==============================================================================
:: 1. Date: 05/11/2569 BE (05 November 2026 CE)
:: 2. File: DB - Converter Portable\set_env.bat
:: 3. Version: 1.3
:: 4. Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine [ Original by DELTA SYNTH ]
:: 5. File Path: DB - Converter Portable\set_env.bat
:: 6. Details: 100% English environment isolation configurator for portable DB Converter with userprofile mapping.
:: ==============================================================================
@echo off
setlocal EnableDelayedExpansion

set "DP0=%~dp0"
set "DP0=%DP0:~0,-1%"

:: --- 1. SET DIRECTORY PATHS ---
set "LOCALENV_DIR=%DP0%\_local_env"
set "TMP_DIR=%LOCALENV_DIR%\_tmp"
set "HOME_DIR=%LOCALENV_DIR%\userprofile"
set "LOCALAPP_DIR=%LOCALENV_DIR%\localappdata"
set "ROAMING_DIR=%LOCALENV_DIR%\userroaming"
set "PYTHON_PATH=%DP0%\runtime"
if not exist "%PYTHON_PATH%\python.exe" (
    if exist "%DP0%\..\runtime\python.exe" (
        set "PYTHON_PATH=%DP0%\..\runtime"
    )
)

:: --- 2. AUTO CREATE FOLDERS ---
if not exist "%TMP_DIR%" mkdir "%TMP_DIR%"
if not exist "%HOME_DIR%" mkdir "%HOME_DIR%"
if not exist "%LOCALAPP_DIR%" mkdir "%LOCALAPP_DIR%"
if not exist "%ROAMING_DIR%" mkdir "%ROAMING_DIR%"

:: --- 3. OVERRIDE WINDOWS ENV ---
endlocal & (
    set "TMP=%TMP_DIR%"
    set "TEMP=%TMP_DIR%"
    set "HOME=%HOME_DIR%"
    set "USERPROFILE=%HOME_DIR%"
    set "HOMEPATH=%HOME_DIR%"
    set "LOCALAPPDATA=%LOCALAPP_DIR%"
    set "APPDATA=%ROAMING_DIR%"
    set "PYTHONHOME="
    set "PYTHONPATH="
    set "PYTHONEXECUTABLE=%PYTHON_PATH%\python.exe"
    set "PYTHONWEXECUTABLE=%PYTHON_PATH%\pythonw.exe"
    set "PYTHON_EXECUTABLE=%PYTHON_PATH%\python.exe"
    set "PYTHON_BIN_PATH=%PYTHON_PATH%\python.exe"
    set "PYTHON_LIB_PATH=%PYTHON_PATH%\Lib\site-packages"
    set "PIP_CACHE_DIR=%LOCALENV_DIR%\pip_cache"
)
exit /b 0
