# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: run_thai_finetune.py
# Version: 1.5
# Target Folder: root/
# Purpose: Unified DiffSinger Fine-Tuning, Zero-Sprawl Project Configurator & OpenUtau Packager.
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
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import yaml

ROOT_DIR = Path(__file__).parent.resolve()
DS_DIR = (
    ROOT_DIR / "DiffSinger"
    if not (ROOT_DIR / "scripts" / "binarize.py").exists()
    and (ROOT_DIR / "DiffSinger" / "scripts" / "binarize.py").exists()
    else ROOT_DIR
)
if str(DS_DIR) not in sys.path:
    sys.path.insert(0, str(DS_DIR))

from utils.bilingual_logger import (
    ensure_utf8_stdio,
    log_error,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()

CONFIGS_DIR = DS_DIR / "configs"
PACKS_DIR = CONFIGS_DIR / "packs"
DICT_DIR = DS_DIR / "dictionaries"
DEFAULT_PROJECT_NAME = "thai_singer"
DEFAULT_DATA_DIR = DS_DIR / "data" / DEFAULT_PROJECT_NAME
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


def log_bi(th: str, en: str, *, level: str = "INFO", code: str = "DS-FT") -> None:
    if level == "ERROR":
        log_error(th, en, code=code)
    elif level == "WARN":
        log_warn(th, en, code=code)
    elif level == "OK":
        log_ok(th, en, code=code)
    else:
        log_info(th, en, code=code)


def _write_yaml_atomic(target: Path, data: Dict) -> Path:
    """Atomically writes UTF-8 YAML via utils.hparams.write_yaml_atomic or temp+os.replace."""
    try:
        from utils.hparams import write_yaml_atomic
        return write_yaml_atomic(target, data)
    except (ImportError, AttributeError):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                yaml.safe_dump(data, fh, allow_unicode=True, default_flow_style=False, sort_keys=False)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target


def _load_yaml_chain(cfg_path: Path) -> Dict:
    """Loads a YAML config resolving base_config recursively without mutating any files."""
    try:
        from utils.hparams import load_config_chain
        return load_config_chain(cfg_path)
    except (ImportError, AttributeError):
        def _merge(dst: dict, src: dict) -> dict:
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    _merge(dst[k], v)
                else:
                    dst[k] = v
            return dst

        def _load(p: Path, seen: Set[str]) -> Dict:
            rp = p.resolve()
            if str(rp) in seen or not rp.is_file():
                return {}
            seen.add(str(rp))
            data = yaml.safe_load(rp.read_text(encoding="utf-8")) or {}
            if not isinstance(data, dict):
                return {}
            merged: Dict = {}
            bases = data.get("base_config", [])
            if isinstance(bases, str):
                bases = [bases]
            for b in bases:
                bp = Path(b)
                if not bp.is_absolute():
                    bp = (rp.parent / bp) if (rp.parent / bp).exists() else (DS_DIR / bp)
                if bp.exists():
                    _merge(merged, _load(bp, seen))
            _merge(merged, data)
            return merged

        return _load(Path(cfg_path), set())


def _is_inside_configs_dir(path: Path) -> bool:
    try:
        path.resolve().relative_to(CONFIGS_DIR.resolve())
        return True
    except ValueError:
        return False


def _sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\s]+', "_", (name or "").strip()).strip("._")
    return cleaned or DEFAULT_PROJECT_NAME


def get_project_config_paths(project_name: str = DEFAULT_PROJECT_NAME, data_root: Optional[Path] = None) -> Tuple[Path, Path]:
    """Returns canonical Tier-2 zero-sprawl config paths under data/<project>/."""
    safe_proj = _sanitize_project_name(project_name)
    base_data = Path(data_root) if data_root is not None else (DS_DIR / "data")
    proj_dir = base_data / safe_proj
    return proj_dir / "config_acoustic.yaml", proj_dir / "config_variance.yaml"


def ensure_project_config(
    project_name: str,
    mode: str,
    base_config_rel: Optional[str] = None,
    *,
    data_root: Optional[Path] = None,
    overwrite_base: bool = False,
) -> Path:
    """Creates or updates a thin Tier-2 config ONLY at data/<project>/config_<mode>.yaml.
    NEVER writes to or mutates tracked files inside configs/.
    """
    safe_proj = _sanitize_project_name(project_name)
    norm_mode = "variance" if str(mode).lower().startswith("var") else "acoustic"
    aco_path, var_path = get_project_config_paths(safe_proj, data_root=data_root)
    target_path = var_path if norm_mode == "variance" else aco_path

    if _is_inside_configs_dir(target_path):
        raise ValueError(f"Refusing to write runtime config inside immutable configs/: {target_path}")

    default_base = f"configs/{norm_mode}_thai_finetune.yaml"
    if not (DS_DIR / default_base).exists():
        default_base = f"configs/{norm_mode}.yaml"
    chosen_base = base_config_rel or default_base

    existing: Dict = {}
    if target_path.is_file():
        try:
            loaded = yaml.safe_load(target_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    if overwrite_base or not existing.get("base_config"):
        existing["base_config"] = [chosen_base]

    # Enforce separate binary_acoustic vs binary_variance dirs to prevent collisions
    existing["binary_data_dir"] = f"data/{safe_proj}/binary_{norm_mode}"

    if not existing.get("datasets"):
        raw_candidate = DS_DIR / "data" / safe_proj / "speaker_01"
        raw_rel = f"data/{safe_proj}/speaker_01" if raw_candidate.exists() else f"data/{safe_proj}/raw"
        existing["datasets"] = [{
            "raw_data_dir": raw_rel,
            "speaker": safe_proj,
            "spk_id": 0,
            "language": "th",
            "test_prefixes": [],
        }]

    _write_yaml_atomic(target_path, existing)
    return target_path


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


def apply_pack_configuration(
    pack_key: str,
    project_name: str = DEFAULT_PROJECT_NAME,
    data_root: Optional[Path] = None,
) -> Dict:
    """Applies a language pack by writing thin project configs under data/<project>/ only.
    Immutable files in configs/ and dictionaries/ are NEVER mutated.
    """
    info = dict(PACK_REGISTRY[pack_key])
    pack_id = info["id"]
    p_dir = PACKS_DIR / pack_id

    log_bi(
        f"กำลังใช้งานชุดภาษา: {info['desc_th']} (เขียนเฉพาะ Config ใน data/{_sanitize_project_name(project_name)}/ ไม่แก้ไข configs/)",
        f"Activating language pack: {pack_id} (writing thin configs under data/{_sanitize_project_name(project_name)}/ only; configs/ remains immutable)",
        code="DS-FT-PACK",
    )

    aco_base = f"configs/packs/{pack_id}/acoustic_config.yaml" if (p_dir / "acoustic_config.yaml").exists() else "configs/acoustic_thai_finetune.yaml"
    var_base = f"configs/packs/{pack_id}/variance_config.yaml" if (p_dir / "variance_config.yaml").exists() else "configs/variance_thai_finetune.yaml"

    aco_cfg = ensure_project_config(project_name, "acoustic", base_config_rel=aco_base, data_root=data_root, overwrite_base=True)
    var_cfg = ensure_project_config(project_name, "variance", base_config_rel=var_base, data_root=data_root, overwrite_base=True)

    info["acoustic_config"] = str(aco_cfg)
    info["variance_config"] = str(var_cfg)
    return info


def sanitize_ja_prefixes(data_dir: Optional[Path] = None) -> List[Path]:
    """Cleans ja/ prefixes ONLY inside user data transcriptions.csv files (never mutates configs/ or dictionaries/)."""
    log_bi(
        "ตรวจสอบและล้างคำนำหน้า ja/ ในไฟล์ transcriptions.csv ของชุดข้อมูล (ไม่แก้ไข configs/ หรือ dictionaries/)",
        "Scanning and cleaning ja/ prefixes in dataset transcriptions.csv files (configs/ and dictionaries/ untouched).",
        code="DS-FT-SAN",
    )
    target_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cleaned_files: List[Path] = []
    if not target_dir.exists():
        return cleaned_files

    for path in sorted(target_dir.rglob("transcriptions.csv")):
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8")
        if "ja/" in raw:
            path.write_text(strip_ja_prefix_text(raw), encoding="utf-8")
            cleaned_files.append(path)
            log_bi(f"ล้าง ja/ ในไฟล์ชุดข้อมูล: {path}", f"Cleaned ja/ in dataset file: {path}", level="OK", code="DS-FT-SAN")
    return cleaned_files


def auto_sync_test_prefixes(
    cfg_path: Path,
    *,
    project_name: Optional[str] = None,
    data_root: Optional[Path] = None,
) -> bool:
    """Validates and populates test_prefixes safely.
    NEVER mutates tracked YAML files under configs/ — if given a path inside configs/,
    writes the thin override into data/<project>/config_<mode>.yaml instead.
    """
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        log_error(
            f"ไม่พบไฟล์ Config: {cfg_path}",
            f"Config file not found: {cfg_path}",
            code="DS-FT-CFG-404",
            fix_th="สร้างไฟล์ Config ประจำโปรเจกต์ที่ data/<project>/config_{acoustic,variance}.yaml ก่อนรัน",
            fix_en="Generate the per-project config under data/<project>/config_{acoustic,variance}.yaml first.",
        )
        return False

    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    merged_cfg = _load_yaml_chain(cfg_path)
    datasets = raw_cfg.get("datasets") or merged_cfg.get("datasets") or []
    if not datasets:
        log_error(
            "ไม่พบรายการ datasets ในไฟล์ Config",
            "No datasets defined in config.",
            code="DS-FT-DS-EMPTY",
            fix_th="เพิ่มข้อมูล datasets (raw_data_dir, speaker, language) ใน data/<project>/config_{acoustic,variance}.yaml",
            fix_en="Add a datasets entry (raw_data_dir, speaker, language) in data/<project>/config_{acoustic,variance}.yaml.",
        )
        return False

    updated = False
    synced_datasets = []
    for ds in datasets:
        ds_copy = dict(ds)
        raw_dir = Path(ds_copy.get("raw_data_dir", ""))
        if not raw_dir.is_absolute():
            raw_dir = DS_DIR / raw_dir
        trns_path = raw_dir / "transcriptions.csv"
        if not trns_path.exists():
            log_error(
                f"ไม่พบไฟล์ transcriptions.csv ที่: {trns_path}",
                f"transcriptions.csv not found at: {trns_path}",
                code="DS-FT-CSV-404",
                fix_th="วางไฟล์ transcriptions.csv และโฟลเดอร์ wavs/ ลงใน raw_data_dir ให้ถูกต้อง",
                fix_en="Place transcriptions.csv and wavs/ inside raw_data_dir.",
            )
            return False

        prefixes = []
        with open(trns_path, "r", encoding="utf-8-sig", newline="") as cf:
            reader = csv.reader(cf)
            next(reader, None)
            for row in reader:
                if row and row[0].strip():
                    prefixes.append(row[0].strip())

        if not prefixes:
            log_error(
                f"ไฟล์ transcriptions.csv ว่างเปล่า: {trns_path}",
                f"transcriptions.csv is empty: {trns_path}",
                code="DS-FT-CSV-EMPTY",
            )
            return False

        existing = [p for p in (ds_copy.get("test_prefixes") or []) if p in prefixes]
        if not existing:
            sample_k = min(3, len(prefixes))
            ds_copy["test_prefixes"] = random.sample(prefixes, sample_k)
            updated = True
        synced_datasets.append(ds_copy)

    if updated:
        if _is_inside_configs_dir(cfg_path):
            mode = "variance" if "variance" in cfg_path.name.lower() else "acoustic"
            safe_proj = _sanitize_project_name(project_name or DEFAULT_PROJECT_NAME)
            target_out = ensure_project_config(safe_proj, mode, data_root=data_root)
            out_cfg = yaml.safe_load(target_out.read_text(encoding="utf-8")) or {}
            out_cfg["datasets"] = synced_datasets
            _write_yaml_atomic(target_out, out_cfg)
            log_warn(
                f"ป้องกันการแก้ไขไฟล์ใน configs/ ({cfg_path.name}) -> บันทึก test_prefixes ลง {target_out} แทน",
                f"Protected immutable configs/ ({cfg_path.name}) -> wrote updated test_prefixes to {target_out} instead.",
                code="DS-FT-ZERO-SPRAWL",
            )
        else:
            raw_cfg["datasets"] = synced_datasets
            _write_yaml_atomic(cfg_path, raw_cfg)
            log_ok(
                f"อัปเดต test_prefixes อัตโนมัติใน {cfg_path} เรียบร้อย",
                f"Auto-updated test_prefixes in {cfg_path}.",
                code="DS-FT-SYNC",
            )
    return True


def run_step(cmd: List[str], step_label: str) -> bool:
    log_bi(f"กำลังเริ่มขั้นตอน: {step_label}", f"Starting step: {step_label}", code="DS-FT-STEP")
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(DS_DIR)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(DS_DIR), env=env)
    if proc.returncode != 0:
        log_error(
            f"ขั้นตอน '{step_label}' ล้มเหลว (Exit Code: {proc.returncode})",
            f"Step '{step_label}' failed (Exit Code: {proc.returncode})",
            code="DS-FT-STEP-ERR",
            fix_th="ตรวจสอบข้อความ Error ด้านบนและตรวจสอบว่าไฟล์ข้อมูล/Checkpoint ครบถ้วน",
            fix_en="Inspect the error output above and verify dataset/checkpoint files exist.",
        )
        return False
    log_ok(f"ขั้นตอน '{step_label}' เสร็จสมบูรณ์!", f"Step '{step_label}' completed!", code="DS-FT-STEP-OK")
    return True


def detect_hw_hparams() -> List[str]:
    try:
        import torch
        if not torch.cuda.is_available():
            log_bi(
                "ตรวจไม่พบการ์ดจอ CUDA -> สลับเป็นโหมด CPU FP32 อัตโนมัติ",
                "No CUDA GPU detected -> Auto-switching to CPU FP32 mode",
                level="WARN",
                code="DS-FT-HW",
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
        code="DS-FT-PACK-OU",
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

    log_ok(
        f"แพ็คคลังเสียงสำเร็จ! นำไฟล์ .zip ไปลากวางใน OpenUtau ได้ทันที: {vb_zip}",
        f"Voicebank packaged! Drag & drop into OpenUtau: {vb_zip}",
        code="DS-FT-PACK-OK",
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
    parser.add_argument("--sanitize-ja", action="store_true", help="Strip ja/ prefixes in dataset transcriptions.csv")
    args = parser.parse_args()

    os.chdir(DS_DIR)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    project_name = _sanitize_project_name(args.project or DEFAULT_PROJECT_NAME)
    proj_dir = DS_DIR / "data" / project_name
    proj_dir.mkdir(parents=True, exist_ok=True)

    pack_info: Optional[Dict] = None
    if args.pack:
        pack_info = apply_pack_configuration(args.pack, project_name=project_name)
        sanitize_ja_prefixes(proj_dir)
    elif args.sanitize_ja:
        sanitize_ja_prefixes(proj_dir)

    aco_cfg = ensure_project_config(project_name, "acoustic")
    var_cfg = ensure_project_config(project_name, "variance")
    aco_exp = f"{project_name}_acoustic"
    var_exp = f"{project_name}_variance"

    if not args.project:
        missing = []
        if args.mode in ("both", "acoustic") and not ACO_CKPT.exists():
            missing.append(str(ACO_CKPT))
        if args.mode in ("both", "variance") and not VAR_CKPT.exists():
            missing.append(str(VAR_CKPT))
        if missing:
            log_error(
                "ไม่พบไฟล์โมเดล *_spk-dropped.ckpt กรุณานำไฟล์มาวางที่:\n  - " + "\n  - ".join(missing),
                "Missing *_spk-dropped.ckpt files. Please place them at:\n  - " + "\n  - ".join(missing),
                code="DS-FT-CKPT-404",
                fix_th="วางไฟล์ Pretrain checkpoint ลงใน checkpoints/pretrain/ หรือระบุ --project เพื่อเทรนจากโปรเจกต์ของคุณเอง",
                fix_en="Place pretrain checkpoints under checkpoints/pretrain/ or pass --project for a custom project.",
            )
            return 1

    run_aco = args.mode in ("both", "acoustic")
    run_var = args.mode in ("both", "variance")

    if run_aco and not auto_sync_test_prefixes(aco_cfg, project_name=project_name):
        return 1
    if run_var and not auto_sync_test_prefixes(var_cfg, project_name=project_name):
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
        if not run_step([py, str(DS_DIR / "scripts" / "binarize.py"), "--config", str(aco_cfg), *reset_flags, *hw_hparams], "Binarize Acoustic"):
            return 1
        if not run_step([py, str(DS_DIR / "scripts" / "train.py"), "--config", str(aco_cfg), "--exp_name", aco_exp, *reset_flags, *hw_hparams], "Train Acoustic"):
            return 1
        if do_export:
            exp_cmd = [py, str(DS_DIR / "scripts" / "export.py"), "acoustic", "--exp", aco_exp]
            out_dir = str(vb_dir / "acoustic") if vb_dir else args.out
            if out_dir:
                exp_cmd.extend(["--out", out_dir])
            if not run_step(exp_cmd, "Export Acoustic ONNX"):
                return 1

    if run_var:
        if not run_step([py, str(DS_DIR / "scripts" / "binarize.py"), "--config", str(var_cfg), *reset_flags, *hw_hparams], "Binarize Variance"):
            return 1
        if not run_step([py, str(DS_DIR / "scripts" / "train.py"), "--config", str(var_cfg), "--exp_name", var_exp, *reset_flags, *hw_hparams], "Train Variance"):
            return 1
        if do_export:
            exp_cmd = [py, str(DS_DIR / "scripts" / "export.py"), "variance", "--exp", var_exp]
            out_dir = str(vb_dir / "variance") if vb_dir else args.out
            if out_dir:
                exp_cmd.extend(["--out", out_dir])
            if not run_step(exp_cmd, "Export Variance ONNX"):
                return 1

    if pack_info is not None:
        build_openutau_voicebank(pack_info)

    log_ok(
        "การทำงานทั้งหมดเสร็จสมบูรณ์!",
        "All selected pipeline steps completed!",
        code="DS-FT-DONE",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
