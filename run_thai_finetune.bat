@echo off
chcp 65001 >nul
setlocal
title DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline
cd /d "%~dp0"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"

set "PY_EXE=python"
if exist "%~dp0miniconda\python.exe" set "PY_EXE=%~dp0miniconda\python.exe"
if exist "%~dp0runtime\python.exe" set "PY_EXE=%~dp0runtime\python.exe"

echo ============================================================
echo   DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline
echo   Runtime: %PY_EXE%
echo   Using:   configs\acoustic_thai_finetune.yaml
echo            configs\variance_thai_finetune.yaml
echo ============================================================

"%PY_EXE%" "%~dp0run_thai_finetune.py" %*
if errorlevel 1 (
    echo.
    echo [ERROR] Fine-tuning stopped with an error. Check messages above.
) else (
    echo.
    echo [OK] Fine-tuning pipeline finished successfully!
)
pause
endlocal
