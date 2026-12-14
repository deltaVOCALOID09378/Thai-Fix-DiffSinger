@echo off
title DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline
cd /d "%~dp0"

set "PY_EXE=python"
if exist "runtime\python.exe" set "PY_EXE=runtime\python.exe"
if exist "miniconda\python.exe" set "PY_EXE=miniconda\python.exe"

echo ============================================================
echo   DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline
echo   Using: configs\acoustic_thai_finetune.yaml
echo          configs\variance_thai_finetune.yaml
echo ============================================================

"%PY_EXE%" run_thai_finetune.py
if errorlevel 1 (
    echo.
    echo [ERROR] Fine-tuning stopped with an error. Check messages above.
) else (
    echo.
    echo [OK] Fine-tuning pipeline finished successfully!
)
pause
