# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: run_thai_finetune.py
# Version: 1.4
# Target Folder: root/
# Purpose: Unified DiffSinger Fine-Tuning, 5-Language Pack Configurator & OpenUtau Packager (merged v1.3 + v3.0).
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set
import yaml

ROOT_DIR = Path(__file__).parent.resolve()
DS_DIR = (
    ROOT_DIR / "DiffSinger"
    if not (ROOT_DIR / "scripts" / "binarize.py").exists()
    and (ROOT_DIR / "DiffSinger" / "scripts" / "binarize.py").exists()
    else ROOT_DIR
)
CONFIGS_DIR = DS_DIR / "configs"
PACKS_DIR = CONFIGS_DIR / "packs"
DICT_DIR = DS_DIR / "dictionaries"
DEFAULT_DATA_DIR = DS_DIR / "data" / "thai_singer"
PRETRAIN_DIR = DS_DIR / "checkpoints" / "pretrain"
EXPORTS_DIR = DS_DIR / "exports"

DEFAULT_ACO_CFG = CONFIGS_DIR / "acoustic_thai_finetune.yaml"
DEFAULT_VAR_CFG = CONFIGS_DIR / "variance_thai_finetune.yaml"
ACO_CKPT = PRETRAIN_DIR / "acoustic_pretrain_spk-dropped.ckpt"
VAR_CKPT = PRETRAIN_DIR / "variance_pretrain_spk-dropped.ckpt"

PACK_REGISTRY: Dict[str, Dict] = {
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

LANG_DICT_FILE: Dict[str, str] = {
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
STOP_SET: Set[str] = {
    "b", "bb", "d", "dd", "dj", "g", "gg", "gj", "k", "kj", "kk",
    "p", "pj", "pp", "t", "tj", "tt", "B", "D", "K", "P", "T",
    "q", "cl", "vf", "gs", "-",
}
NASAL_SET: Set[str] = {"m", "mj", "mm", "n", "ng", "nj", "nn", "ny", "gn", "nh", "N", "M", "NG"}
LIQUID_SET: Set[str] = {"l", "lj", "ll", "lh", "lw", "r", "rj", "rr", "rs", "rt", "rz", "dx", "L"}
SEMIVOWEL_SET: Set[str] = {"w", "ww", "y", "yy_c", "W", "Y"}
AFFRICATE_SET: Set[str] = {"c", "ch", "cz", "dz", "dzz", "j", "jh", "jj", "pf", "tch", "ts"}


def log_bi(th: str, en: str) -> None:
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def strip_ja_prefix_text(text: str) -> str:
    return re.sub(r"\bja/", "", text)


def select_pack_interactive(cli_pack: Optional[str] = None) -> str:
    if cli_pack and cli_pack in PACK_REGISTRY:
        return cli_pack

    print("\n============================================================================")
    print("  DELTA SYNTH - เลือกชุดภาษาสำหรับเทรนและแพ็ค OpenUtau (PRINTmov TH Primary)")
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
            shutil.copy2(p_dir / "acoustic_config.yaml", DEFAULT_ACO_CFG)
        if (p_dir / "variance_config.yaml").exists():
            shutil.copy2(p_dir / "variance_config.yaml", DEFAULT_VAR_CFG)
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
        DEFAULT_ACO_CFG,
        DEFAULT_VAR_CFG,
    ]
    if DEFAULT_DATA_DIR.exists():
        targets.extend(DEFAULT_DATA_DIR.rglob("transcriptions.csv"))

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
            raw_dir = DS_DIR / raw_dir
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

        # Keep existing valid test_prefixes if present, otherwise sample up to 3
        existing = [p for p in (ds.get("test_prefixes") or []) if p in prefixes]
        if not existing:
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
    env["PYTHONPATH"] = str(DS_DIR)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(DS_DIR), env=env)
    if proc.returncode != 0:
        log_bi(
            f"ขั้นตอน '{step_label}' ล้มเหลว (Exit Code: {proc.returncode})",
            f"Step '{step_label}' failed (Exit Code: {proc.returncode})",
        )
        return False
    log_bi(f"ขั้นตอน '{step_label}' เสร็จสมบูรณ์!", f"Step '{step_label}' completed!")
    return True


def detect_hw_hparams() -> List[str]:
    try:
        import torch
        if not torch.cuda.is_available():
            log_bi(
                "ตรวจไม่พบการ์ดจอ CUDA -> สลับเป็นโหมด CPU FP32 อัตโนมัติ",
                "No CUDA GPU detected -> Auto-switching to CPU FP32 mode",
            )
            return ["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"]
    except Exception:
        return ["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"]
    return []


def get_python_executable() -> str:
    for candidate in (
        ROOT_DIR / "runtime" / "python.exe",
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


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
    vb_tmp_zip = EXPORTS_DIR / f".{vb_name}.zip.tmp"
    vb_dir.mkdir(parents=True, exist_ok=True)

    log_bi(
        f"กำลังแพ็คคลังเสียง OpenUtau: {vb_name} ({len(pack_info['langs'])} ภาษา)",
        f"Packaging OpenUtau Voicebank: {vb_name} ({len(pack_info['langs'])} languages)",
    )

    (vb_dir / "character.txt").write_text(
        f"name={vb_name}\n"
        "author=DELTA SYNTH\n"
        "web=https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger\n"
        "version=3.1.0\n"
        f"description={pack_info['desc_th']} | Thai Standard: PRINTmov\n",
        encoding="utf-8",
    )
    (vb_dir / "character.yaml").write_text(
        yaml.dump(
            {
                "name": vb_name,
                "singer_type": "diffsinger",
                "default_phonemizer": "OpenUtau.Core.DiffSinger.DiffSingerThaiPhonemizer",
                "text_file_encoding": "utf-8",
                "subbanks": [{"color": "", "prefix": "", "suffix": "", "tone_ranges": ["C1-B7"]}],
            },
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    selected_paths = [DICT_DIR / LANG_DICT_FILE[lang] for lang in pack_info["langs"] if lang in LANG_DICT_FILE]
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

    credits_src = DS_DIR / "CREDITS_PHONEMES.md"
    if credits_src.exists():
        shutil.copy2(credits_src, vb_dir / "CREDITS_PHONEMES.md")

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

    with zipfile.ZipFile(vb_tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(vb_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=f"{vb_name}/{fp.relative_to(vb_dir)}")
    vb_tmp_zip.replace(vb_zip)

    log_bi(
        f"แพ็คคลังเสียงสำเร็จ! นำไฟล์ .zip ไปลากวางใน OpenUtau ได้ทันที: {vb_zip}",
        f"Voicebank packaged! Drag & drop into OpenUtau: {vb_zip}",
    )
    return vb_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="DELTA SYNTH Unified DiffSinger Fine-Tune & OpenUtau Packager")
    parser.add_argument("--project", type=str, default="", help="Project folder under data/ (empty = default thai_singer finetune)")
    parser.add_argument("--pack", type=str, default=None, choices=list(PACK_REGISTRY.keys()), help="Language pack 1..5 (applies pack config + OpenUtau packaging)")
    parser.add_argument("--mode", choices=["both", "acoustic", "variance"], default="both", help="Which model(s) to train")
    parser.add_argument("--export", action="store_true", help="Export ONNX after training")
    parser.add_argument("--out", type=str, default="", help="Output directory for ONNX export")
    parser.add_argument("--no-reset", action="store_true", help="Resume training without --reset")
    parser.add_argument("--sanitize-ja", action="store_true", help="Strip ja/ prefixes across configs, dicts, and transcriptions")
    args = parser.parse_args()

    os.chdir(DS_DIR)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pack_info: Optional[Dict] = None
    if args.pack:
        pack_info = apply_pack_configuration(args.pack)
        sanitize_ja_prefixes()
    elif args.sanitize_ja:
        sanitize_ja_prefixes()

    if args.project:
        proj_dir = DS_DIR / "data" / args.project
        aco_cfg = proj_dir / "config_acoustic.yaml"
        var_cfg = proj_dir / "config_variance.yaml"
        aco_exp = f"{args.project}_acoustic"
        var_exp = f"{args.project}_variance"
    else:
        aco_cfg = DEFAULT_ACO_CFG
        var_cfg = DEFAULT_VAR_CFG
        aco_exp = "thai_singer_acoustic"
        var_exp = "thai_singer_variance"

        missing = []
        if args.mode in ("both", "acoustic") and not ACO_CKPT.exists():
            missing.append(str(ACO_CKPT))
        if args.mode in ("both", "variance") and not VAR_CKPT.exists():
            missing.append(str(VAR_CKPT))
        if missing:
            log_bi(
                "ไม่พบไฟล์โมเดล *_spk-dropped.ckpt กรุณานำไฟล์มาวางที่:\n  - " + "\n  - ".join(missing),
                "Missing *_spk-dropped.ckpt files. Please place them at:\n  - " + "\n  - ".join(missing),
            )
            return 1

    run_aco = args.mode in ("both", "acoustic")
    run_var = args.mode in ("both", "variance")

    if run_aco and not auto_sync_test_prefixes(aco_cfg):
        return 1
    if run_var and not auto_sync_test_prefixes(var_cfg):
        return 1

    py = get_python_executable()
    hw_hparams = detect_hw_hparams()
    reset_flags = [] if args.no_reset else ["--reset"]
    do_export = args.export or (pack_info is not None)

    vb_dir = (EXPORTS_DIR / pack_info["name"]) if pack_info else None
    if vb_dir:
        (vb_dir / "acoustic").mkdir(parents=True, exist_ok=True)
        (vb_dir / "variance").mkdir(parents=True, exist_ok=True)

    if run_aco:
        if not run_step([py, "scripts/binarize.py", "--config", str(aco_cfg), *reset_flags, *hw_hparams], "Binarize Acoustic"):
            return 1
        if not run_step([py, "scripts/train.py", "--config", str(aco_cfg), "--exp_name", aco_exp, *reset_flags, *hw_hparams], "Train Acoustic"):
            return 1
        if do_export:
            exp_cmd = [py, "scripts/export.py", "acoustic", "--exp", aco_exp]
            out_dir = str(vb_dir / "acoustic") if vb_dir else args.out
            if out_dir:
                exp_cmd.extend(["--out", out_dir])
            if not run_step(exp_cmd, "Export Acoustic ONNX"):
                return 1

    if run_var:
        if not run_step([py, "scripts/binarize.py", "--config", str(var_cfg), *reset_flags, *hw_hparams], "Binarize Variance"):
            return 1
        if not run_step([py, "scripts/train.py", "--config", str(var_cfg), "--exp_name", var_exp, *reset_flags, *hw_hparams], "Train Variance"):
            return 1
        if do_export:
            exp_cmd = [py, "scripts/export.py", "variance", "--exp", var_exp]
            out_dir = str(vb_dir / "variance") if vb_dir else args.out
            if out_dir:
                exp_cmd.extend(["--out", out_dir])
            if not run_step(exp_cmd, "Export Variance ONNX"):
                return 1

    if pack_info is not None:
        build_openutau_voicebank(pack_info)

    log_bi(
        "การทำงานทั้งหมดเสร็จสมบูรณ์!",
        "All selected pipeline steps completed!",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
