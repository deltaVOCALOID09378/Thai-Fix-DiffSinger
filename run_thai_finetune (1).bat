@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================================
echo   DELTA SYNTH - DiffSinger Fine-Tune ^& OpenUtau Packager (v3.0)
echo   Primary Thai Phonemes: PRINTmov Official Standard
echo ============================================================================
echo.
echo Select Language Pack:
echo   [1] Pack 1 (7 Lang Full - Mastered Only): TH EN JP CH KO FR ES
echo   [2] Pack 2 (3 Lang Basic - Practice/Test): TH EN JP
echo   [3] Pack 3 (4 Lang): TH EN JP CH
echo   [4] Pack 4 (5 Lang): TH EN JP CH KO
echo   [5] Pack 5 (15 Lang Global/Euro): TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV
echo.
set /p PACK_CHOICE="Enter pack number [1-5] (Default = 2): "
if "%PACK_CHOICE%"=="" set PACK_CHOICE=2

set "PY_CMD=python"
if exist "venv\Scripts\python.exe" set "PY_CMD=venv\Scripts\python.exe"
if exist "env\python.exe" set "PY_CMD=env\python.exe"

echo.
echo [INFO] Launching Pipeline with Pack %PACK_CHOICE% using %PY_CMD% ...
"%PY_CMD%" run_thai_finetune.py --pack %PACK_CHOICE%

echo.
pause
