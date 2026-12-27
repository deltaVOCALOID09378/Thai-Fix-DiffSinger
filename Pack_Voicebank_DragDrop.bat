@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : Pack_Voicebank_DragDrop.bat
REM 3. Version     : v1.1.0
REM 4. Target Path : DiffSinger\Pack_Voicebank_DragDrop.bat
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by Patiphat Wongyai (Delta)
REM 6. Purpose     : Drag-and-drop export, rename, and ready-to-use OpenUtau
REM                  DiffSinger Voicebank (.zip + folder) & RVC packager.
REM ==============================================================================

setlocal EnableExtensions EnableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

if not exist "%SCRIPT_DIR%\logs" mkdir "%SCRIPT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%SCRIPT_DIR%\logs\Pack_Voicebank_DragDrop.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Pack_Voicebank_DragDrop.bat (v1.1.0)

title DELTA SYNTH - Drag and Drop Voicebank Packager [v1.1.0]

set "PYTHONHOME="
set "PYTHONPATH=%SCRIPT_DIR%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0"
set "no_proxy=localhost,127.0.0.1,0.0.0.0"

set "PYTHON_EXE="
for %%P in ("%SCRIPT_DIR%\..\runtime\python.exe") do (
    if exist "%%~fP" set "PYTHON_EXE=%%~fP"
)
if not defined PYTHON_EXE (
    if exist "%SCRIPT_DIR%\runtime\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%\runtime\python.exe"
    ) else (
        set "PYTHON_EXE=python"
    )
)

set "PACKER_PY=%SCRIPT_DIR%\scripts\pack_voicebank_dragdrop.py"
if not exist "%PACKER_PY%" (
    if exist "%SCRIPT_DIR%\pack_voicebank_dragdrop.py" (
        set "PACKER_PY=%SCRIPT_DIR%\pack_voicebank_dragdrop.py"
    ) else (
        echo.
        echo [ERROR] Helper script not found: "%SCRIPT_DIR%\scripts\pack_voicebank_dragdrop.py"
        echo         Please place pack_voicebank_dragdrop.py inside DiffSinger\scripts\.
        >>"%LOG_FILE%" echo [ERROR] %date% %time% - Missing pack_voicebank_dragdrop.py
        echo.
        pause
        endlocal & exit /b 1
    )
)

:MAIN_LOOP
cls
echo ==============================================================================
echo   DELTA SYNTH - Drag ^& Drop Voicebank Packager [v1.1.0]
echo   Drop trained model folders ^(Acoustic / Variance / ONNX / RVC^) to package
echo   Python Runtime : "%PYTHON_EXE%"
echo ==============================================================================
echo.

if "%~1"=="" (
    echo [INFO] Standalone mode: drag and drop a trained model folder here and press Enter
    echo        ^(or type EXIT to quit^):
    echo.
    set "MANUAL_PATH="
    set /p "MANUAL_PATH=Folder Path > "
    if not defined MANUAL_PATH goto :END_SCRIPT
    set "MANUAL_PATH=!MANUAL_PATH:"=!"
    if /i "!MANUAL_PATH!"=="EXIT" goto :END_SCRIPT
    if not exist "!MANUAL_PATH!" (
        echo.
        echo [ERROR] Target folder or file was not found: "!MANUAL_PATH!"
        >>"%LOG_FILE%" echo [ERROR] Target not found: "!MANUAL_PATH!"
        pause
        goto :MAIN_LOOP
    )
    >>"%LOG_FILE%" echo [PACK] Packaging target: "!MANUAL_PATH!"
    "%PYTHON_EXE%" "%PACKER_PY%" "!MANUAL_PATH!"
    set "EXIT_CODE=!ERRORLEVEL!"
) else (
    >>"%LOG_FILE%" echo [PACK] Packaging drag-and-drop targets: %*
    "%PYTHON_EXE%" "%PACKER_PY%" %*
    set "EXIT_CODE=!ERRORLEVEL!"
)

echo.
if "!EXIT_CODE!"=="0" (
    echo [DONE] Voicebank packaging completed successfully!
    >>"%LOG_FILE%" echo [DONE] %date% %time% - Completed with code 0
) else (
    echo [WARN] Packaging exited with code !EXIT_CODE!. Review messages above.
    >>"%LOG_FILE%" echo [WARN] %date% %time% - Exited with code !EXIT_CODE!
)
echo.
if not "%~1"=="" (
    pause
    goto :END_SCRIPT
)
echo [READY] Press any key to package another folder or close this window...
pause >nul
goto :MAIN_LOOP

:END_SCRIPT
endlocal
exit /b 0
