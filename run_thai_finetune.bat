@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : run_thai_finetune.bat
REM 3. Version     : v1.2
REM 4. Target Path : DiffSinger\run_thai_finetune.bat
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by DELTA SYNTH
REM 6. Purpose     : Launch Thai DiffSinger Fine-Tuning & OpenUtau Packager with
REM                  language pack selector, isolated runtime, and persistent log.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%SCRIPT_DIR%\logs\run_thai_finetune.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running DiffSinger\run_thai_finetune.bat (v1.2)

title DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline (v1.2)

set "PYTHONHOME="
set "PYTHONPATH=%SCRIPT_DIR%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_EXE="
for %%P in ("%SCRIPT_DIR%\..\runtime\python.exe") do if exist "%%~fP" set "PY_EXE=%%~fP"
if not defined PY_EXE if exist "%SCRIPT_DIR%\runtime\python.exe" set "PY_EXE=%SCRIPT_DIR%\runtime\python.exe"
if not defined PY_EXE if exist "%SCRIPT_DIR%\miniconda\python.exe" set "PY_EXE=%SCRIPT_DIR%\miniconda\python.exe"
if not defined PY_EXE if exist "%SCRIPT_DIR%\venv\Scripts\python.exe" set "PY_EXE=%SCRIPT_DIR%\venv\Scripts\python.exe"
if not defined PY_EXE set "PY_EXE=python"

echo ============================================================================
echo   DELTA SYNTH - DiffSinger Fine-Tune ^& OpenUtau Packager ^(v3.1 / Bat v1.2^)
echo   Primary Thai Phonemes: PRINTmov Official Standard
echo   Runtime: "%PY_EXE%"
echo ============================================================================
echo.
echo Select Language Pack ^(or 0 to use current configs as-is^):
echo   [0] Current configs ^(configs\acoustic_thai_finetune.yaml ^& variance^)
echo   [1] Pack 1 ^(7 Lang Full - Mastered Only^): TH EN JP CH KO FR ES
echo   [2] Pack 2 ^(3 Lang Basic - Practice/Test^): TH EN JP
echo   [3] Pack 3 ^(4 Lang^): TH EN JP CH
echo   [4] Pack 4 ^(5 Lang^): TH EN JP CH KO
echo   [5] Pack 5 ^(15 Lang Global/Euro^): TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV
echo.
set "PACK_CHOICE="
set /p "PACK_CHOICE=Enter choice [0-5] (Default = 0): "
if "%PACK_CHOICE%"=="" set "PACK_CHOICE=0"

echo.
>>"%LOG_FILE%" echo [LAUNCH] %date% %time% - Pack=%PACK_CHOICE% Python="%PY_EXE%"
if "%PACK_CHOICE%"=="0" (
    echo [INFO] Launching Pipeline with current configs using "%PY_EXE%" ...
    "%PY_EXE%" "%SCRIPT_DIR%\run_thai_finetune.py" %*
) else (
    echo [INFO] Launching Pipeline with Pack %PACK_CHOICE% using "%PY_EXE%" ...
    "%PY_EXE%" "%SCRIPT_DIR%\run_thai_finetune.py" --pack %PACK_CHOICE% %*
)
set "EXIT_CODE=%ERRORLEVEL%"
>>"%LOG_FILE%" echo [END] %date% %time% - Exited with code %EXIT_CODE%

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Fine-tuning stopped with exit code %EXIT_CODE%. Check messages above.
) else (
    echo.
    echo [OK] Fine-tuning pipeline finished successfully!
)

echo.
pause
endlocal & exit /b %EXIT_CODE%
