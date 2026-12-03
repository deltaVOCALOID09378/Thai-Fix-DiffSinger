@echo off
title DELTA SYNTH - LiveSync Google Drive to Local PC (Thai-Fix-DiffSinger)
cd /d "%~dp0"

set "DRIVE_FOLDER_ID=1ryBY59wxpmER3LP1BcczA9UIaufQqNCm"
set "SRC_DRIVE="

if exist "G:\.shortcut-targets-by-id\%DRIVE_FOLDER_ID%" (
    set "SRC_DRIVE=G:\.shortcut-targets-by-id\%DRIVE_FOLDER_ID%"
) else if exist "G:\My Drive\Thai-Fix-DiffSinger" (
    set "SRC_DRIVE=G:\My Drive\Thai-Fix-DiffSinger"
) else if exist "%USERPROFILE%\Google Drive\Thai-Fix-DiffSinger" (
    set "SRC_DRIVE=%USERPROFILE%\Google Drive\Thai-Fix-DiffSinger"
)

if "%SRC_DRIVE%"=="" (
    echo [WARN] Google Drive Desktop sync folder not found automatically.
    set /p "SRC_DRIVE=Please drag or paste your Google Drive Thai-Fix-DiffSinger folder path: "
)

if not exist "%SRC_DRIVE%" (
    echo [ERROR] Source folder not found: %SRC_DRIVE%
    pause
    exit /b 1
)

echo ============================================================
echo   Syncing latest files from Google Drive to Local PC...
echo   Source: %SRC_DRIVE%
echo   Target: %cd%
echo ============================================================

if not exist ".delta_backup" mkdir ".delta_backup"
robocopy "%SRC_DRIVE%" "%cd%" /E /XO /R:2 /W:1 /XD ".git" "__pycache__" ".delta_backup" "checkpoints" "data"

echo.
echo [OK] Local PC files updated to the latest version!
pause
