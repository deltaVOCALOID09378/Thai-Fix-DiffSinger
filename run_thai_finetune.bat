@echo off
REM ============================================================================
REM File Name: run_thai_finetune.bat
REM Version: 1.1
REM Target Folder: root/
REM Purpose: Launch Thai DiffSinger Fine-Tuning & OpenUtau Packager with Pack selector and local runtime isolation.
REM Credits: Made And Checked By DELTA SYNTH & All Agentic AI
REM Original by: DELTA SYNTH
REM ============================================================================
chcp 65001 >nul
setlocal EnableDelayedExpansion
title DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline
cd /d "%~dp0"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"

set "PY_EXE=python"
if exist "%~dp0venv\Scripts\python.exe" set "PY_EXE=%~dp0venv\Scripts\python.exe"
if exist "%~dp0env\python.exe" set "PY_EXE=%~dp0env\python.exe"
if exist "%~dp0miniconda\python.exe" set "PY_EXE=%~dp0miniconda\python.exe"
if exist "%~dp0runtime\python.exe" set "PY_EXE=%~dp0runtime\python.exe"

echo ============================================================================
echo   DELTA SYNTH - DiffSinger Fine-Tune ^& OpenUtau Packager (v3.1)
echo   Primary Thai Phonemes: PRINTmov Official Standard
echo   Runtime: %PY_EXE%
echo ============================================================================
echo.
echo Select Language Pack (or 0 to use current configs as-is):
echo   [0] Current configs (configs\acoustic_thai_finetune.yaml ^& variance)
echo   [1] Pack 1 (7 Lang Full - Mastered Only): TH EN JP CH KO FR ES
echo   [2] Pack 2 (3 Lang Basic - Practice/Test): TH EN JP
echo   [3] Pack 3 (4 Lang): TH EN JP CH
echo   [4] Pack 4 (5 Lang): TH EN JP CH KO
echo   [5] Pack 5 (15 Lang Global/Euro): TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV
echo.
set /p PACK_CHOICE="Enter choice [0-5] (Default = 0): "
if "%PACK_CHOICE%"=="" set "PACK_CHOICE=0"

echo.
if "%PACK_CHOICE%"=="0" (
    echo [INFO] Launching Pipeline with current configs using "%PY_EXE%" ...
    "%PY_EXE%" "%~dp0run_thai_finetune.py" %*
) else (
    echo [INFO] Launching Pipeline with Pack %PACK_CHOICE% using "%PY_EXE%" ...
    "%PY_EXE%" "%~dp0run_thai_finetune.py" --pack %PACK_CHOICE% %*
)

if errorlevel 1 (
    echo.
    echo [ERROR] Fine-tuning stopped with an error. Check messages above.
) else (
    echo.
    echo [OK] Fine-tuning pipeline finished successfully!
)

echo.
pause
endlocal
