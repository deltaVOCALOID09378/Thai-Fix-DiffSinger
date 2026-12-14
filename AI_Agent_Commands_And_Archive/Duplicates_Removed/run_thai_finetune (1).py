# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: run_thai_finetune.py
# Version: 2.0
# Target Folder: root/
# Purpose: Automated End-to-End DiffSinger Pipeline:
#          1. Sanitize ja/ prefixes & verify TH/EN/JA dictionaries
#          2. Binarize & Fine-Tune Acoustic + Variance (*_spk-dropped.ckpt)
#          3. Export ONNX models (acoustic + variance)
#          4. Package ready-to-use OpenUtau Voicebank (.zip) for TH / EN / JA
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import os
import re
import sys
import csv
import yaml
import shutil
import random
import zipfile
import subprocess
from pathlib import Path
from typing import Dict, List, Set

ROOT_DIR = Path(__file__).parent.resolve()
CONFIGS_DIR = ROOT_DIR / "configs"
DICT_DIR = ROOT_DIR / "dictionaries"
DATA_DIR = ROOT_DIR / "data" / "thai_singer"
PRETRAIN_DIR = ROOT_DIR / "checkpoints" / "pretrain"
EXPORTS_DIR = ROOT_DIR / "exports"

ACO_CFG = CONFIGS_DIR / "acoustic_thai_finetune.yaml"
VAR_CFG = CONFIGS_DIR / "variance_thai_finetune.yaml"
ACO_CKPT = PRETRAIN_DIR / "acoustic_pretrain_spk-dropped.ckpt"
VAR_CKPT = PRETRAIN_DIR / "variance_pretrain_spk-dropped.ckpt"

VOICEBANK_NAME = "DELTA_SYNTH_TH_EN_JA_Voicebank"
VOICEBANK_DIR = EXPORTS_DIR / VOICEBANK_NAME
VOICEBANK_ZIP = EXPORTS_DIR / f"{VOICEBANK_NAME}.zip"

VOWEL_SET: Set[str] = {
    "a", "aa", "i", "ii", "u", "uu", "e", "ee", "o", "oo",
    "ae", "aee", "ao", "aoo", "er", "err", "eu", "euu", "ue", "uee",
    "ia", "ua", "Ua", "am", "au", "ay", "ai", "aw", "oi", "oy", "ui",
    "ah", "ax", "eh", "ey", "ih", "iy", "ow", "uh", "uw",
    "A", "I", "U", "E", "O", "SP", "AP", "pau", "sil", "br",
}
STOP_SET: Set[str] = {"b", "d", "g", "k", "kh", "kk", "p", "ph", "pp", "t", "th", "tt", "k_", "p_", "t_", "q", "cl", "vf"}
NASAL_SET: Set[str] = {"m", "n", "ng", "N", "m_", "n_", "ng_"}
LIQUID_SET: Set[str] = {"l", "r", "dx"}
SEMIVOWEL_SET: Set[str] = {"w", "y", "w_", "y_"}
AFFRICATE_SET: Set[str] = {"ch", "j", "jh", "ts", "ky", "gy", "ny", "hy", "by", "py", "my", "ry"}


def log_bi(th: str, en: str) -> None:
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def strip_ja_prefix_text(text: str) -> str:
    return re.sub(r"\bja/", "", text)


def sanitize_ja_prefixes() -> None:
    """ลบ prefix ja/ ออกจากไฟล์ config, merge_list, merged.yaml และ transcriptions.csv ทั้งหมด"""
    log_bi(
        "ขั้นตอนที่ 1: ตรวจสอบและล้างหน่วยเสียงที่มีคำนำหน้า ja/ ออกจากระบบทั้งหมด",
        "Step 1: Scanning and removing all ja/ prefixes across configs, dictionaries, and transcriptions.",
    )
    targets = [
        DICT_DIR / "merge_list.yaml",
        DICT_DIR / "merged.yaml",
        DICT_DIR / "langloader.yaml",
        ACO_CFG,
        VAR_CFG,
    ]
    if DATA_DIR.exists():
        targets.extend(DATA_DIR.rglob("transcriptions.csv"))

    cleaned_count = 0
    for path in targets:
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        if "ja/" in raw:
            updated = strip_ja_prefix_text(raw)
            path.write_text(updated, encoding="utf-8")
            cleaned_count += 1
            log_bi(f"  -> ล้างหน่วยเสียง ja/ ในไฟล์: {path}", f"  -> Removed ja/ prefix in: {path}")

    if cleaned_count == 0:
        log_bi(
            "  -> ตรวจสอบแล้ว ไม่พบหน่วยเสียง ja/ ตกค้างในระบบ",
            "  -> Verified: No ja/ prefixes remain in the workspace.",
        )


def ensure_trilingual_dictionaries() -> None:
    """ตรวจสอบว่ามีพจนานุกรมครบทั้ง 3 ภาษา (th, en, ja) โดยไม่มี zh หรือ ja/"""
    DICT_DIR.mkdir(parents=True, exist_ok=True)
    ja_dict = DICT_DIR / "japanese_dict.txt"
    en_dict = DICT_DIR / "arpasing_dict.txt"

    if not ja_dict.exists():
        ja_lines = [
            "a\ta", "i\ti", "u\tu", "e\te", "o\to",
            "ka\tk a", "ki\tk i", "ku\tk u", "ke\tk e", "ko\tk o",
            "sa\ts a", "shi\tsh i", "su\ts u", "se\ts e", "so\ts o",
            "ta\tt a", "chi\tch i", "tsu\tts u", "te\tt e", "to\tt o",
            "na\tn a", "ni\tn i", "nu\tn u", "ne\tn e", "no\tn o",
            "ha\th a", "hi\thy i", "fu\tf u", "he\th e", "ho\th o",
            "ma\tm a", "mi\tm i", "mu\tm u", "me\tm e", "mo\tm o",
            "ya\ty a", "yu\ty u", "yo\ty o",
            "ra\tr a", "ri\tr i", "ru\tr u", "re\tr e", "ro\tr o",
            "wa\tw a", "wo\to", "N\tN", "cl\tcl", "vf\tvf",
        ]
        ja_dict.write_text("\n".join(ja_lines) + "\n", encoding="utf-8")
        log_bi("สร้างพจนานุกรมภาษาญี่ปุ่น (japanese_dict.txt) อัตโนมัติแล้ว", "Auto-created japanese_dict.txt.")

    if not en_dict.exists():
        en_lines = [
            "aa\taa", "ae\tae", "ah\tah", "ao\tao", "aw\taw", "ax\tax", "ay\tay",
            "eh\teh", "er\ter", "ey\tey", "ih\tih", "iy\tiy", "ow\tow", "oy\toy",
            "uh\tuh", "uw\tuw", "b\tb", "ch\tch", "d\td", "dh\tdh", "dx\tdx",
            "f\tf", "g\tg", "hh\thh", "jh\tjh", "k\tk", "l\tl", "m\tm", "n\tn",
            "ng\tng", "p\tp", "r\tr", "s\ts", "sh\tsh", "t\tt", "th\tth", "v\tv",
            "w\tw", "y\ty", "z\tz", "zh\tzh", "cl\tcl", "vf\tvf",
        ]
        en_dict.write_text("\n".join(en_lines) + "\n", encoding="utf-8")
        log_bi("สร้างพจนานุกรมภาษาอังกฤษ (arpasing_dict.txt) อัตโนมัติแล้ว", "Auto-created arpasing_dict.txt.")


def auto_sync_test_prefixes(cfg_path: Path) -> bool:
    if not cfg_path.exists():
        log_bi(f"ไม่พบไฟล์ Config: {cfg_path}", f"Config file not found: {cfg_path}")
        return False

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    datasets = cfg.get("datasets", [])
    if not datasets:
        log_bi("ไม่พบรายการ datasets ในไฟล์ Config", "No datasets defined in config.")
        return False

    updated = False
    for ds in datasets:
        raw_dir = Path(ds.get("raw_data_dir", ""))
        if not raw_dir.is_absolute():
            raw_dir = ROOT_DIR / raw_dir
        trns_path = raw_dir / "transcriptions.csv"
        if not trns_path.exists():
            log_bi(
                f"ไม่พบไฟล์ transcriptions.csv ที่: {trns_path}",
                f"transcriptions.csv not found at: {trns_path}",
            )
            return False

        prefixes = []
        with open(trns_path, "r", encoding="utf-8", newline="") as cf:
            reader = csv.reader(cf)
            next(reader, None)
            for row in reader:
                if row and row[0].strip():
                    prefixes.append(row[0].strip())

        if not prefixes:
            log_bi(
                f"ไฟล์ transcriptions.csv ว่างเปล่า: {trns_path}",
                f"transcriptions.csv is empty: {trns_path}",
            )
            return False

        sample_k = min(3, len(prefixes))
        ds["test_prefixes"] = random.sample(prefixes, sample_k)
        updated = True

    if updated:
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        log_bi(
            f"อัปเดต test_prefixes อัตโนมัติใน {cfg_path.name} เรียบร้อย",
            f"Auto-updated test_prefixes in {cfg_path.name}.",
        )
    return True


def run_step(cmd: List[str], step_label: str) -> bool:
    log_bi(f"กำลังเริ่มขั้นตอน: {step_label}", f"Starting step: {step_label}")
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    if proc.returncode != 0:
        log_bi(
            f"ขั้นตอน '{step_label}' ล้มเหลว (Exit Code: {proc.returncode})",
            f"Step '{step_label}' failed (Exit Code: {proc.returncode})",
        )
        return False
    log_bi(f"ขั้นตอน '{step_label}' เสร็จสมบูรณ์!", f"Step '{step_label}' completed!")
    return True


def classify_phoneme(ph: str) -> str:
    base = ph.split("/")[-1]
    if base in VOWEL_SET:
        return "vowel"
    if base in STOP_SET:
        return "stop"
    if base in NASAL_SET:
        return "nasal"
    if base in LIQUID_SET:
        return "liquid"
    if base in SEMIVOWEL_SET:
        return "semivowel"
    if base in AFFRICATE_SET:
        return "affricate"
    return "fricative"


def build_openutau_voicebank() -> None:
    """ประกอบไฟล์ OpenUtau Voicebank (TH/EN/JA เท่านั้น ไม่มี ja/) และบีบอัดเป็น .zip พร้อมใช้งานทันที"""
    log_bi(
        "ขั้นตอนที่ 6: กำลังแพ็คคลังเสียง OpenUtau สำเร็จรูป (ภาษาไทย / อังกฤษ / ญี่ปุ่น โดยไม่มี ja/)",
        "Step 6: Packaging ready-to-use OpenUtau Voicebank (TH/EN/JA only, no ja/ prefix).",
    )
    VOICEBANK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. character.txt
    (VOICEBANK_DIR / "character.txt").write_text(
        f"name={VOICEBANK_NAME}\n"
        "author=DELTA SYNTH\n"
        "web=https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger\n"
        "version=3.0.0\n"
        "description=DELTA SYNTH DiffSinger Voicebank (Thai, English, Japanese Only - No ja/ Prefix)\n",
        encoding="utf-8",
    )

    # 2. character.yaml
    character_yaml = {
        "name": VOICEBANK_NAME,
        "singer_type": "diffsinger",
        "default_phonemizer": "OpenUtau.Core.DiffSinger.DiffSingerThaiPhonemizer",
        "text_file_encoding": "utf-8",
        "subbanks": [{"color": "", "prefix": "", "suffix": "", "tone_ranges": ["C1-B7"]}],
    }
    with open(VOICEBANK_DIR / "character.yaml", "w", encoding="utf-8") as f:
        yaml.dump(character_yaml, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    # 3. dsdict.yaml (Unified TH + EN + JA without any ja/ prefix)
    symbols_map: Dict[str, str] = {}
    entries: List[Dict[str, object]] = []
    seen_graphemes: Set[str] = set()

    for lang_file in ["thai_dict.txt", "arpasing_dict.txt", "japanese_dict.txt"]:
        dict_path = DICT_DIR / lang_file
        if not dict_path.exists():
            continue
        for line in dict_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split(maxsplit=1)
            if len(parts) < 2:
                continue
            grapheme = parts[0].strip()
            phonemes = [strip_ja_prefix_text(p.strip()) for p in parts[1].split() if p.strip()]
            for p in phonemes:
                if p not in symbols_map:
                    symbols_map[p] = classify_phoneme(p)
            if grapheme not in seen_graphemes:
                seen_graphemes.add(grapheme)
                entries.append({"grapheme": grapheme, "phonemes": phonemes})

    for sp in ["SP", "AP", "pau", "sil", "br"]:
        symbols_map.setdefault(sp, "vowel")

    dsdict_data = {
        "symbols": [{"symbol": k, "type": v} for k, v in symbols_map.items()],
        "entries": entries,
    }
    with open(VOICEBANK_DIR / "dsdict.yaml", "w", encoding="utf-8") as f:
        yaml.dump(dsdict_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    # 4. dsconfig.yaml
    dsconfig = {
        "phonemes": "dsdict.yaml",
        "acoustic": "acoustic/acoustic.onnx",
        "vocoder": "nsf_hifigan",
        "dur": "variance/dur.onnx",
        "linguistic": "variance/linguistic.onnx",
        "pitch": "variance/pitch.onnx",
        "variance": "variance/variance.onnx",
        "hidden_size": 384,
        "use_lang_id": True,
        "use_spk_id": False,
        "use_energy_embed": True,
        "use_breathiness_embed": True,
        "use_key_shift_embed": True,
        "use_speed_embed": True,
        "use_shallow_diffusion": True,
        "max_depth": 0.4,
        "sample_rate": 44100,
        "hop_size": 512,
        "win_size": 2048,
        "fft_size": 2048,
        "num_mel_bins": 128,
        "mel_fmin": 40.0,
        "mel_fmax": 16000.0,
        "mel_base": "e",
        "predict_dur": True,
        "predict_pitch": True,
        "predict_energy": True,
        "predict_breathiness": True,
    }
    with open(VOICEBANK_DIR / "dsconfig.yaml", "w", encoding="utf-8") as f:
        yaml.dump(dsconfig, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    # 5. Zip ready-to-install OpenUtau archive
    with zipfile.ZipFile(VOICEBANK_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in VOICEBANK_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{VOICEBANK_NAME}/{file_path.relative_to(VOICEBANK_DIR)}")

    log_bi(
        f"แพ็คคลังเสียง OpenUtau เสร็จสมบูรณ์! นำไฟล์นี้ไปลากวางใน OpenUtau ได้ทันที: {VOICEBANK_ZIP}",
        f"OpenUtau Voicebank packaged! Drag and drop this file into OpenUtau: {VOICEBANK_ZIP}",
    )


def main() -> int:
    os.chdir(ROOT_DIR)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sanitize ja/ and ensure TH/EN/JA dictionaries
    ensure_trilingual_dictionaries()
    sanitize_ja_prefixes()

    # 2. Verify Pretrain Checkpoints & Dataset
    missing = []
    if not ACO_CKPT.exists():
        missing.append(str(ACO_CKPT))
    if not VAR_CKPT.exists():
        missing.append(str(VAR_CKPT))
    if missing:
        log_bi(
            "ไม่พบไฟล์โมเดล *_spk-dropped.ckpt กรุณานำไฟล์มาวางที่:\n  - " + "\n  - ".join(missing),
            "Missing *_spk-dropped.ckpt files. Please place them at:\n  - " + "\n  - ".join(missing),
        )
        return 1

    if not auto_sync_test_prefixes(ACO_CFG) or not auto_sync_test_prefixes(VAR_CFG):
        log_bi(
            "กรุณานำชุดข้อมูลเสียง (wavs/ และ transcriptions.csv) มาวางใน data/thai_singer/speaker_01 ก่อนเริ่มเทรน",
            "Please place your dataset (wavs/ and transcriptions.csv) in data/thai_singer/speaker_01 before training.",
        )
        return 1

    py = sys.executable

    # 3. Binarize & Fine-Tune Acoustic
    if not run_step([py, "scripts/binarize.py", "--config", str(ACO_CFG), "--reset"], "Binarize Acoustic"):
        return 1
    if not run_step([py, "scripts/train.py", "--config", str(ACO_CFG), "--exp_name", "thai_singer_acoustic", "--reset"], "Fine-tune Acoustic"):
        return 1

    # 4. Binarize & Fine-Tune Variance
    if not run_step([py, "scripts/binarize.py", "--config", str(VAR_CFG), "--reset"], "Binarize Variance"):
        return 1
    if not run_step([py, "scripts/train.py", "--config", str(VAR_CFG), "--exp_name", "thai_singer_variance", "--reset"], "Fine-tune Variance"):
        return 1

    # 5. Export ONNX Acoustic & Variance
    aco_out = VOICEBANK_DIR / "acoustic"
    var_out = VOICEBANK_DIR / "variance"
    aco_out.mkdir(parents=True, exist_ok=True)
    var_out.mkdir(parents=True, exist_ok=True)

    if not run_step([py, "scripts/export.py", "acoustic", "--exp", "thai_singer_acoustic", "--out", str(aco_out)], "Export Acoustic ONNX"):
        return 1
    if not run_step([py, "scripts/export.py", "variance", "--exp", "thai_singer_variance", "--out", str(var_out)], "Export Variance ONNX"):
        return 1

    # 6. Package Ready-to-Use OpenUtau Voicebank (.zip)
    build_openutau_voicebank()

    log_bi(
        "ดำเนินการครบทุกขั้นตอนตั้งแต่ต้นจนจบเรียบร้อยแล้ว!",
        "All pipeline stages completed from start to finish!",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())