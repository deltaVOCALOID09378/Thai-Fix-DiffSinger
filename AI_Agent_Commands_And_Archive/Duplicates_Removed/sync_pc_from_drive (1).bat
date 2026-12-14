@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================================
echo   DELTA SYNTH - Thai-Fix-DiffSinger PC Sync Utility (v2.0 TH/EN/JA Clean)
echo ============================================================================
echo.

if not exist "configs" mkdir "configs"
if not exist "dictionaries" mkdir "dictionaries"
if not exist "checkpoints\pretrain" mkdir "checkpoints\pretrain"
if not exist "data\thai_singer\speaker_01" mkdir "data\thai_singer\speaker_01"
if not exist "exports" mkdir "exports"

echo [1/10] Updating delta_core.py ...
curl -L -s "https://drive.google.com/uc?export=download&id=1p86YnR0P9j_2LiXhVSbZkMBM596Mps3D" -o "delta_core.py"

echo [2/10] Updating run_thai_finetune.py (v2.0 End-to-End + OpenUtau Packager) ...
curl -L -s "https://drive.google.com/uc?export=download&id=19JVFt4DtP3noXbRYItCURK5gtxNsHocn" -o "run_thai_finetune.py"

echo [3/10] Updating run_thai_finetune.bat ...
curl -L -s "https://drive.google.com/uc?export=download&id=1arWqdb4KLK7ghr2-xClHujV1t09dWFrh" -o "run_thai_finetune.bat"

echo [4/10] Updating configs\acoustic_thai_finetune.yaml ...
curl -L -s "https://drive.google.com/uc?export=download&id=1p94R9Qjy8_B0_C7lbxvvWqqeWINbUclH" -o "configs\acoustic_thai_finetune.yaml"

echo [5/10] Updating configs\variance_thai_finetune.yaml ...
curl -L -s "https://drive.google.com/uc?export=download&id=1rjweTMLJB8G32gB9qLqCp-C0IW219xO-" -o "configs\variance_thai_finetune.yaml"

echo [6/10] Updating dictionaries\langloader.yaml (TH/EN/JA Only) ...
curl -L -s "https://drive.google.com/uc?export=download&id=1ZyPxkE-SVoW7IB8Kp04MvlLyk9FbN6g5" -o "dictionaries\langloader.yaml"

echo [7/10] Updating dictionaries\merge_list.yaml (No ja/ Prefix) ...
curl -L -s "https://drive.google.com/uc?export=download&id=1XH4-TuDDVxsDo1ucgYqnC9oqUZqF44pn" -o "dictionaries\merge_list.yaml"

echo [8/10] Updating dictionaries\thai_dict.txt ...
curl -L -s "https://drive.google.com/uc?export=download&id=1bwMfM87XA0ZOB9wg-0h0qFKtMhcCxuKN" -o "dictionaries\thai_dict.txt"

echo [9/10] Updating dictionaries\japanese_dict.txt ...
curl -L -s "https://drive.google.com/uc?export=download&id=1GrunIi8GD6NDnPExLSRE4hJtxHHpweS3" -o "dictionaries\japanese_dict.txt"

echo [10/10] Updating dictionaries\arpasing_dict.txt ...
curl -L -s "https://drive.google.com/uc?export=download&id=1qynw9umK6TG-ulMJCxnSmQ2YoYT2fpKH" -o "dictionaries\arpasing_dict.txt"

echo.
echo [OK] All latest Thai-Fix-DiffSinger files (TH/EN/JA, Zero ja/) synced to PC!
echo Next Step:
echo   1. Put *_spk-dropped.ckpt into checkpoints\pretrain\
echo   2. Put wavs\ and transcriptions.csv into data\thai_singer\speaker_01\
echo   3. Double-click run_thai_finetune.bat to train + export + pack OpenUtau .zip
echo.
pause
