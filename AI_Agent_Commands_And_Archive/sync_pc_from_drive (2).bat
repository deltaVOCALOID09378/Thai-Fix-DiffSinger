@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================================
echo   DELTA SYNTH - Thai-Fix-DiffSinger PC Sync Utility (v3.0 - 5 Packs + Printmov)
echo ============================================================================
echo.

if not exist "configs\packs\pack_1_full_7lang" mkdir "configs\packs\pack_1_full_7lang"
if not exist "configs\packs\pack_2_basic_3lang" mkdir "configs\packs\pack_2_basic_3lang"
if not exist "configs\packs\pack_3_asia_4lang" mkdir "configs\packs\pack_3_asia_4lang"
if not exist "configs\packs\pack_4_asia_5lang" mkdir "configs\packs\pack_4_asia_5lang"
if not exist "configs\packs\pack_5_global_15lang" mkdir "configs\packs\pack_5_global_15lang"
if not exist "dictionaries" mkdir "dictionaries"
if not exist "checkpoints\pretrain" mkdir "checkpoints\pretrain"
if not exist "data\thai_singer\speaker_01" mkdir "data\thai_singer\speaker_01"
if not exist "exports" mkdir "exports"

echo [1/4] Updating Core Scripts & Credits ...
curl -L -s "https://drive.google.com/uc?export=download&id=1p86YnR0P9j_2LiXhVSbZkMBM596Mps3D" -o "delta_core.py"
curl -L -s "https://drive.google.com/uc?export=download&id=1z7sj7IIGkCo0zhMKEHOL_BENyKw1nb9q" -o "run_thai_finetune.py"
curl -L -s "https://drive.google.com/uc?export=download&id=1JGMA7tfkBOXaev5wXQ0mxqq6yJUNpnmK" -o "run_thai_finetune.bat"
curl -L -s "https://drive.google.com/uc?export=download&id=1vT5ecR6ZMU4D0Vvf9V7FN7MesEqzk8qUfUb8JJzg5hA" -o "CREDITS_PHONEMES.md"

echo [2/4] Updating Dictionaries (PRINTmov TH Primary + 14 Languages) ...
curl -L -s "https://drive.google.com/uc?export=download&id=1LyPWVz65ToKOoePHSa4er8h92OFzUexb" -o "dictionaries\thai_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1qynw9umK6TG-ulMJCxnSmQ2YoYT2fpKH" -o "dictionaries\arpasing_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1k9MHSWfJifGAvRvCR84po_O2XKAastAB" -o "dictionaries\japanese_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1x626WXHZhsg2RdHE33perpLnfnQUu67m" -o "dictionaries\opencpop-extension.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1CbgNUmQiXar7I-LXI1qp_ofNYqk0EfQx" -o "dictionaries\korean_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1jMzu87l7gqdJwJ0mgHvnP8pwIHmxPV1M" -o "dictionaries\french_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1M2avrYeOXzScExuZfkbBNqsGvWtV4rK5" -o "dictionaries\spanish_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1eGQTPKpI1gScDGfcuaSXoE8WbivChjBd" -o "dictionaries\russian_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1k4U9AzR-7EP_RPqlggrIQk1X7Kd02L10" -o "dictionaries\german_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1NCe5z9TO0kV0g8jP773u65EXeJjQnQau" -o "dictionaries\finnish_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=17xCRjUFFgIerLFPCOC-fA-xCcnpfVgfe" -o "dictionaries\italian_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1Sd8wj62fQWj3TQiCvToWKoPRLG2AreSI" -o "dictionaries\portuguese_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1plomQb9xGyxxRQb91JYHPRY8HuezwFnu" -o "dictionaries\polish_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1n8tuuI1ini_s5VNNxTt3FETPkaie5G-i" -o "dictionaries\dutch_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1ofENhxfkcprpFY415_GvHr-1zTuUyCv4" -o "dictionaries\swedish_dict.txt"
curl -L -s "https://drive.google.com/uc?export=download&id=1XH4-TuDDVxsDo1ucgYqnC9oqUZqF44pn" -o "dictionaries\merge_list.yaml"

echo [3/4] Updating All 5 Language Pack Configs ...
curl -L -s "https://drive.google.com/uc?export=download&id=1ppVYlSNLe0_iegSuESDzjGBcWYtARVcm" -o "configs\packs\pack_1_full_7lang\acoustic_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1P0tum9ZZsenkHdy5x74HV0sLZ3rqXHy2" -o "configs\packs\pack_1_full_7lang\variance_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1LBqW5FFsJh4T9lJTNLVxFk4mDKxv-372" -o "configs\packs\pack_1_full_7lang\langloader.yaml"

curl -L -s "https://drive.google.com/uc?export=download&id=1jSYfUw3_4bCZmYdIk-2WrfWZxj-9ktTJ" -o "configs\packs\pack_2_basic_3lang\acoustic_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=10P0Ke96NS2kIbK1d_wmDpjfgpCvfUVQK" -o "configs\packs\pack_2_basic_3lang\variance_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1A1krLIZNpRByO-BSPmU652QxycM9KTYs" -o "configs\packs\pack_2_basic_3lang\langloader.yaml"

curl -L -s "https://drive.google.com/uc?export=download&id=1lTTrOgGM1It61oJndzfbThhJm4LM5HWW" -o "configs\packs\pack_3_asia_4lang\acoustic_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1brbRiY1RaweTHhDxKIp8PoCSRlzftSYa" -o "configs\packs\pack_3_asia_4lang\variance_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1sMOgYu4VyZAKn596taZgXBXv8FmOPQTe" -o "configs\packs\pack_3_asia_4lang\langloader.yaml"

curl -L -s "https://drive.google.com/uc?export=download&id=1QmL59Dern11rJ4_LUv6SCDi1mDHi8Nzp" -o "configs\packs\pack_4_asia_5lang\acoustic_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1ZK-4jb8Mpi6I31MnSYTvmBPkGMlgqWAc" -o "configs\packs\pack_4_asia_5lang\variance_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=10wj2kh3CHV9AMTiUS4szOI-wDhAGPs3d" -o "configs\packs\pack_4_asia_5lang\langloader.yaml"

curl -L -s "https://drive.google.com/uc?export=download&id=1R58ymSNwMQ3OlCWpLut2HRBaduvwQTLT" -o "configs\packs\pack_5_global_15lang\acoustic_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1v35v0R2z_IahY1zzExyDxKcbZJUVe18l" -o "configs\packs\pack_5_global_15lang\variance_config.yaml"
curl -L -s "https://drive.google.com/uc?export=download&id=1dzF7Bc6Tp3AGB2bRf1C4tF00bx1dtsW4" -o "configs\packs\pack_5_global_15lang\langloader.yaml"

echo [4/4] Sync Complete!
echo.
echo [OK] All 5 Language Packs + PRINTmov Thai Standard + Credits synced to PC!
echo Next Step: Double-click run_thai_finetune.bat and choose Pack [1-5].
echo.
pause
