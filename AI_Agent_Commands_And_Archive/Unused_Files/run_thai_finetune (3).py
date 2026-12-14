# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: run_thai_finetune.py
# Version: 3.0
# Target Folder: root/
# Purpose: Automated End-to-End DiffSinger Pipeline with 5 Language Packs
#          - Thai Phonemes: PRINTmov Official Standard (Primary in all cases)
#          - 5 Selectable Packs:
#            1) TH EN JP CH KO FR ES (7 Lang Full - Mastered)
#            2) TH EN JP (3 Lang Basic - Beginner/Practice/Test)
#            3) TH EN JP CH (4 Lang Pack)
#            4) TH EN JP CH KO (5 Lang Pack)
#            5) TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV (15 Lang Global/Euro)
#          - Auto-clean ja/ prefix -> Binarize -> Train -> Export ONNX -> Pack OpenUtau .zip
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI (Phoneme Credits in CREDITS_PHONEMES.md)
# ==============================================================================

import os
import re
import sys
import csv
import yaml
import shutil
import random
import zipfile
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Set

ROOT_DIR = Path(__file__).parent.resolve()
CONFIGS_DIR = ROOT_DIR / "configs"
PACKS_DIR = CONFIGS_DIR / "packs"
DICT_DIR = ROOT_DIR / "dictionaries"
DATA_DIR = ROOT_DIR / "data" / "thai_singer"
PRETRAIN_DIR = ROOT_DIR / "checkpoints" / "pretrain"
EXPORTS_DIR = ROOT_DIR / "exports"

ACO_CFG = CONFIGS_DIR / "acoustic_thai_finetune.yaml"
VAR_CFG = CONFIGS_DIR / "variance_thai_finetune.yaml"
ACO_CKPT = PRETRAIN_DIR / "acoustic_pretrain_spk-dropped.ckpt"
VAR_CKPT = PRETRAIN_DIR / "variance_pretrain_spk-dropped.ckpt"

PACK_REGISTRY = {
    "1": {
        "id": "pack_1_full_7lang",
        "name": "DELTA_SYNTH_7Lang_Full_Voicebank",
        "desc_th": "Pack 1 (7 ภาษาเต็มรูปแบบ): TH EN JP CH KO FR ES (สำหรับผู้ชำนาญแล้ว)",
        "langs": ["th", "en", "ja", "zh", "ko", "fr", "es"],
    },
    "2": {
        "id": "pack_2_basic_3lang",
        "name": "DELTA_SYNTH_3Lang_Basic_Voicebank",
        "desc_th": "Pack 2 (3 ภาษาเบสิก): TH EN JP (สำหรับเริ่มต้น ฝึกฝน และทดสอบ)",
        "langs": ["th", "en", "ja"],
    },
    "3": {
        "id": "pack_3_asia_4lang",
        "name": "DELTA_SYNTH_4Lang_Voicebank",
        "desc_th": "Pack 3 (4 ภาษา): TH EN JP CH",
        "langs": ["th", "en", "ja", "zh"],
    },
    "4": {
        "id": "pack_4_asia_5lang",
        "name": "DELTA_SYNTH_5Lang_Voicebank",
        "desc_th": "Pack 4 (5 ภาษา): TH EN JP CH KO",
        "langs": ["th", "en", "ja", "zh", "ko"],
    },
    "5": {
        "id": "pack_5_global_15lang",
        "name": "DELTA_SYNTH_15Lang_EuroGlobal_Voicebank",
        "desc_th": "Pack 5 (15 ภาษายุโรป+เอเชีย): TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV",
        "langs": ["th", "en", "ja", "zh", "ko", "fr", "es", "ru", "de", "fi", "it", "pt", "pl", "nl", "sv"],
    },
}

LANG_DICT_FILE = {
    "th": "thai_dict.txt",          # Credit: PRINTmov (Printto Magicbeat)
    "en": "arpasing_dict.txt",      # Credit: CMUdict / OpenUtau EN ARPA
    "ja": "japanese_dict.txt",      # Credit: OpenUtau / openvpi DiffSinger
    "zh": "opencpop-extension.txt", # Credit: Opencpop / openvpi DiffSinger
    "ko": "korean_dict.txt",        # Credit: OpenUtau DIFFS KO Contributors
    "fr": "french_dict.txt",        # Credit: Millefeuille Team (Spose et al.)
    "es": "spanish_dict.txt",       # Credit: Namine Criss / OpenUtau DIFFS ES+
    "ru": "russian_dict.txt",       # Credit: OpenUtau DIFFS RU Contributors
    "de": "german_dict.txt",        # Credit: DIFFS DE MARZ Contributors
    "fi": "finnish_dict.txt",       # Credit: OpenUtau Nordic Contributors
    "it": "italian_dict.txt",       # Credit: OpenUtau DIFFS IT Contributors
    "pt": "portuguese_dict.txt",    # Credit: Team BRAPA (DIFFS BRAPA)
    "pl": "polish_dict.txt",        # Credit: OpenUtau European Contributors
    "nl": "dutch_dict.txt",         # Credit: OpenUtau European Contributors
    "sv": "swedish_dict.txt",       # Credit: OpenUtau Nordic Contributors
}

VOWEL_SET: Set[str] = {
    "a", "aa", "ae", "ah", "ai", "an", "ao", "au", "aw", "ax", "ay",
    "e", "ee", "eh", "ei", "en", "eo", "er", "eu", "ey",
    "i", "ia", "ie", "ih", "ii", "in", "iy",
    "o", "oe", "oeh", "oh", "oi", "on", "oo", "ou", "ow", "oy",
    "u", "ua", "ue", "uh", "ui", "un", "uu", "uw",
    "y", "yy", "sch", "schwa",
    "A", "E", "I", "O", "U", "Ua",
    "SP", "AP", "pau", "sil", "br",
}
STOP_SET: Set[str] = {"b", "bb", "d", "dd", "dj", "g", "gg", "gj", "k", "kj", "kk", "p", "pj", "pp", "t", "tj", "tt", "B", "D", "K", "P", "T", "q", "cl", "vf", "gs", "-"}
NASAL_SET: Set[str] = {"m", "mj", "mm", "n", "ng", "nj", "nn", "ny", "gn", "nh", "N", "M", "NG"}
LIQUID_SET: Set[str] = {"l", "lj", "ll", "lh", "lw", "r", "rj", "rr", "rs", "rt", "rz", "dx", "L"}
SEMIVOWEL_SET: Set[str] = {"w", "ww", "y", "yy_c", "W", "Y"}
AFFRICATE_SET: Set[str] = {"c", "ch", "cz", "dz", "dzz", "j", "jh", "jj", "pf", "tch", "ts"}


def log_bi(th: str, en: str) -> None:
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def strip_ja_prefix_text(text: str) -> str:
    return re.sub(r"\bja/", "", text)


def select_pack_interactive(cli_pack: str = None) -> str:
    if cli_pack and cli_pack in PACK_REGISTRY:
        return cli_pack

    print("\n============================================================================")
    print("  DELTA SYNTH - เลือกชุดภาษาสำหรับเทรนและแพ็ค OpenUtau (Printmov TH Primary)")
    print("============================================================================")
    for key, info in PACK_REGISTRY.items():
        print(f"  [{key}] {info['desc_th']}")
    print("============================================================================")
    try:
        choice = input("กรุณาเลือกหมายเลขแพ็ค [1-5] (ค่าเริ่มต้น = 2 สำหรับเริ่มต้น/ทดสอบ): ").strip()
    except EOFError:
        choice = "2"
    return choice if choice in PACK_REGISTRY else "2"


def apply_pack_configuration(pack_key: str) -> Dict:
    info = PACK_REGISTRY[pack_key]
    pack_id = info["id"]
    p_dir = PACKS_DIR / pack_id

    log_bi(
        f"กำลังใช้งานชุดภาษา: {info['desc_th']} (ภาษาไทยใช้ชุดหน่วยเสียง PRINTmov เป็นหลัก)",
        f"Activating language pack: {pack_id} (Thai uses PRINTmov phoneme set as primary)",
    )

    if p_dir.exists():
        if (p_dir / "acoustic_config.yaml").exists():
            shutil.copy2(p_dir / "acoustic_config.yaml", ACO_CFG)
        if (p_dir / "variance_config.yaml").exists():
            shutil.copy2(p_dir / "variance_config.yaml", VAR_CFG)
        if (p_dir / "langloader.yaml").exists():
            shutil.copy2(p_dir / "langloader.yaml", DICT_DIR / "langloader.yaml")
    return info


def sanitize_ja_prefixes() -> None:
    log_bi(
        "ตรวจสอบและล้างหน่วยเสียงที่มีคำนำหน้า ja/ ออกจากระบบทั้งหมด",
        "Scanning and removing all ja/ prefixes across configs, dictionaries, and transcriptions.",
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

    for path in targets:
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        if "ja/" in raw:
            path.write_text(strip_ja_prefix_text(raw), encoding="utf-8")
            log_bi(f"  -> ล้าง ja/ ในไฟล์: {path.name}", f"  -> Cleaned ja/ in: {path.name}")


def auto_sync_test_prefixes(cfg_path: Path) -> bool:
    if not cfg_path.exists():
        log_bi(f"ไม่พบไฟล์ Config: {cfg_path}", f"Config file not found: {cfg_path}")
        return False

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    datasets = cfg.get("datasets", [])
    if not datasets:
        return False

    for ds in datasets:
        raw_dir = Path(ds.get("raw_data_dir", ""))
        if not raw_dir.is_absolute():
            raw_dir = ROOT_DIR / raw_dir
        trns_path = raw_dir / "transcriptions.csv"
        if not trns_path.exists():
            log_bi(f"ไม่พบไฟล์ transcriptions.csv ที่: {trns_path}", f"transcriptions.csv not found at: {trns_path}")
            return False

        prefixes = []
        with open(trns_path, "r", encoding="utf-8", newline="") as cf:
            reader = csv.reader(cf)
            next(reader, None)
            for row in reader:
                if row and row[0].strip():
                    prefixes.append(row[0].strip())

        if not prefixes:
            return False
        ds["test_prefixes"] = random.sample(prefixes, min(3, len(prefixes)))

    cfg_path.write_text(yaml.dump(cfg, allow_unicode=True, default_flow_style=False, sort_keys=False), encoding="utf-8")
    return True


def run_step(cmd: List[str], step_label: str) -> bool:
    log_bi(f"กำลังเริ่มขั้นตอน: {step_label}", f"Starting step: {step_label}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    if proc.returncode != 0:
        log_bi(f"ขั้นตอน '{step_label}' ล้มเหลว (Exit Code: {proc.returncode})", f"Step '{step_label}' failed (Exit Code: {proc.returncode})")
        return False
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


def build_dict_yaml(dict_files: List[Path]) -> Dict:
    symbols_map: Dict[str, str] = {}
    entries: List[Dict[str, object]] = []
    seen_graphemes: Set[str] = set()

    for dict_path in dict_files:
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

    return {
        "symbols": [{"symbol": k, "type": v} for k, v in symbols_map.items()],
        "entries": entries,
    }


def build_openutau_voicebank(pack_info: Dict) -> Path:
    vb_name = pack_info["name"]
    vb_dir = EXPORTS_DIR / vb_name
    vb_zip = EXPORTS_DIR / f"{vb_name}.zip"
    vb_dir.mkdir(parents=True, exist_ok=True)

    log_bi(
        f"กำลังแพ็คคลังเสียง OpenUtau: {vb_name} ({len(pack_info['langs'])} ภาษา)",
        f"Packaging OpenUtau Voicebank: {vb_name} ({len(pack_info['langs'])} languages)",
    )

    # 1. character.txt & character.yaml (Printmov Thai Phonemizer as primary)
    (vb_dir / "character.txt").write_text(
        f"name={vb_name}\n"
        "author=DELTA SYNTH\n"
        "web=https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger\n"
        "version=3.0.0\n"
        f"description={pack_info['desc_th']} | Thai Standard: PRINTmov\n",
        encoding="utf-8",
    )
    (vb_dir / "character.yaml").write_text(
        yaml.dump({
            "name": vb_name,
            "singer_type": "diffsinger",
            "default_phonemizer": "OpenUtau.Core.DiffSinger.DiffSingerThaiPhonemizer",
            "text_file_encoding": "utf-8",
            "subbanks": [{"color": "", "prefix": "", "suffix": "", "tone_ranges": ["C1-B7"]}],
        }, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    # 2. Main unified dsdict.yaml + per-language dsdict-<lang>.yaml
    selected_paths = [DICT_DIR / LANG_DICT_FILE[l] for l in pack_info["langs"] if l in LANG_DICT_FILE]
    main_dict = build_dict_yaml(selected_paths)
    (vb_dir / "dsdict.yaml").write_text(
        yaml.dump(main_dict, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    for lang in pack_info["langs"]:
        d_file = DICT_DIR / LANG_DICT_FILE[lang]
        if d_file.exists():
            lang_dict = build_dict_yaml([d_file])
            (vb_dir / f"dsdict-{lang}.yaml").write_text(
                yaml.dump(lang_dict, allow_unicode=True, default_flow_style=False, sort_keys=False),
                encoding="utf-8",
            )

    # 3. Copy CREDITS_PHONEMES.md into voicebank
    credits_src = ROOT_DIR / "CREDITS_PHONEMES.md"
    if credits_src.exists():
        shutil.copy2(credits_src, vb_dir / "CREDITS_PHONEMES.md")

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
    (vb_dir / "dsconfig.yaml").write_text(
        yaml.dump(dsconfig, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    # 5. Zip package
    with zipfile.ZipFile(vb_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in vb_dir.rglob("*"):
            if fp.is_file():
                zf.write(fp, arcname=f"{vb_name}/{fp.relative_to(vb_dir)}")

    log_bi(
        f"แพ็คคลังเสียงสำเร็จ! นำไฟล์ .zip ไปลากวางใน OpenUtau ได้ทันที: {vb_zip}",
        f"Voicebank packaged! Drag & drop into OpenUtau: {vb_zip}",
    )
    return vb_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="DELTA SYNTH DiffSinger Multi-Pack Fine-Tune & OpenUtau Packager")
    parser.add_argument("--pack", type=str, default=None, choices=list(PACK_REGISTRY.keys()), help="Language pack 1..5")
    args = parser.parse_args()

    os.chdir(ROOT_DIR)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pack_key = select_pack_interactive(args.pack)
    pack_info = apply_pack_configuration(pack_key)
    sanitize_ja_prefixes()

    missing = [str(p) for p in [ACO_CKPT, VAR_CKPT] if not p.exists()]
    if missing:
        log_bi(
            "ไม่พบไฟล์โมเดล *_spk-dropped.ckpt กรุณานำไฟล์มาวางที่:\n  - " + "\n  - ".join(missing),
            "Missing *_spk-dropped.ckpt files:\n  - " + "\n  - ".join(missing),
        )
        return 1

    if not auto_sync_test_prefixes(ACO_CFG) or not auto_sync_test_prefixes(VAR_CFG):
        log_bi(
            "กรุณานำชุดข้อมูลเสียง (wavs/ และ transcriptions.csv) มาวางใน data/thai_singer/speaker_01 ก่อนเริ่มเทรน",
            "Please place your dataset (wavs/ and transcriptions.csv) in data/thai_singer/speaker_01.",
        )
        return 1

    py = sys.executable
    if not run_step([py, "scripts/binarize.py", "--config", str(ACO_CFG), "--reset"], "Binarize Acoustic"):
        return 1
    if not run_step([py, "scripts/train.py", "--config", str(ACO_CFG), "--exp_name", "thai_singer_acoustic", "--reset"], "Fine-tune Acoustic"):
        return 1
    if not run_step([py, "scripts/binarize.py", "--config", str(VAR_CFG), "--reset"], "Binarize Variance"):
        return 1
    if not run_step([py, "scripts/train.py", "--config", str(VAR_CFG), "--exp_name", "thai_singer_variance", "--reset"], "Fine-tune Variance"):
        return 1

    vb_dir = EXPORTS_DIR / pack_info["name"]
    (vb_dir / "acoustic").mkdir(parents=True, exist_ok=True)
    (vb_dir / "variance").mkdir(parents=True, exist_ok=True)

    if not run_step([py, "scripts/export.py", "acoustic", "--exp", "thai_singer_acoustic", "--out", str(vb_dir / "acoustic")], "Export Acoustic ONNX"):
        return 1
    if not run_step([py, "scripts/export.py", "variance", "--exp", "thai_singer_variance", "--out", str(vb_dir / "variance")], "Export Variance ONNX"):
        return 1

    build_openutau_voicebank(pack_info)
    return 0


if __name__ == "__main__":
    sys.exit(main())