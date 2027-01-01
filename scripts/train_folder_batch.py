# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: train_folder_batch.py
# Version: 1.1
# Target Folder: scripts/
# Purpose: Batch folder trainer with automatic path resolution, zero-sprawl config redirection (never mutating configs/), and bilingual diagnostics.
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

DIFFSINGER_ROOT = Path(__file__).resolve().parent.parent
if str(DIFFSINGER_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSINGER_ROOT))

from utils.bilingual_logger import (
    ensure_utf8_stdio,
    log_error,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()

CONFIGS_DIR = DIFFSINGER_ROOT / "configs"
LINE_SEP = "-" * 84

IGNORE_YAML_NAMES = {
    "dsdict.yaml",
    "langloader.yaml",
    "merge_list.yaml",
    "base.yaml",
    "base_acoustic.yaml",
    "base_variance.yaml",
    "th-th.yaml",
    "en_us.yaml",
}


def _write_yaml_atomic(target: Path, data: dict) -> Path:
    try:
        from utils.hparams import write_yaml_atomic
        return write_yaml_atomic(target, data)
    except (ImportError, AttributeError):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False, default_flow_style=False)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target


def _is_inside_configs_dir(path: Path) -> bool:
    try:
        path.resolve().relative_to(CONFIGS_DIR.resolve())
        return True
    except ValueError:
        return False


def _detect_mode(cfg: dict, cfg_path: Path) -> str:
    combined = f"{cfg.get('task_cls', '')} {cfg.get('binarizer_cls', '')} {cfg_path.name}".lower()
    if "variance" in combined:
        return "variance"
    return "acoustic"


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\s]+', "_", (name or "").strip()).strip("._")
    return cleaned or "batch_project"


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand and cand.exists():
            return cand.resolve()
    return None


def _resolve_checkpoint_file(raw_val: str, extra_dirs: List[Path]) -> Optional[Path]:
    if not raw_val:
        return None
    p = Path(str(raw_val))
    if p.exists():
        return p.resolve()
    if not p.is_absolute() and (DIFFSINGER_ROOT / p).exists():
        return (DIFFSINGER_ROOT / p).resolve()

    fname = p.name
    candidates: List[Path] = []
    for d in extra_dirs:
        candidates.append(d / fname)
    ckpt_root = DIFFSINGER_ROOT / "checkpoints"
    if ckpt_root.is_dir():
        for found in ckpt_root.rglob(fname):
            if found.is_file():
                candidates.append(found)
    return _find_first_existing(candidates)


def _resolve_dict_file(raw_val: str, config_dir: Path) -> Optional[Path]:
    if not raw_val:
        return None
    p = Path(str(raw_val))
    if p.exists():
        return p.resolve()
    if not p.is_absolute() and (DIFFSINGER_ROOT / p).exists():
        return (DIFFSINGER_ROOT / p).resolve()

    fname = p.name
    dict_dir = DIFFSINGER_ROOT / "dictionaries"
    candidates = [
        config_dir / fname,
        dict_dir / fname,
    ]
    if fname.lower() in {"dictionary-custom.txt", "custom_dictionary.txt"}:
        candidates.extend([
            dict_dir / "custom_dictionary.txt",
            dict_dir / "thai_dict.txt",
            DIFFSINGER_ROOT / "checkpoints" / "pretrain" / "custom_dictionary.txt",
        ])
    return _find_first_existing(candidates)


def _infer_exp_name(cfg: dict, cfg_path: Path) -> str:
    work_dir_val = str(cfg.get("work_dir") or "").strip()
    if work_dir_val:
        leaf = Path(work_dir_val).name
        if leaf and leaf.lower() not in {"checkpoints", "model", "work_dir", "binary", "binary_acoustic", "binary_variance"}:
            return leaf
    stem = cfg_path.stem
    if stem.lower() in {"config", "config_acoustic", "config_variance"}:
        parent = cfg_path.parent.name
        if parent.lower() in {"binary", "binary_acoustic", "binary_variance"}:
            return cfg_path.parent.parent.name
        return parent
    return stem


def resolve_and_patch_config(
    cfg_path: Path,
    *,
    output_data_root: Optional[Path] = None,
) -> Tuple[Path, str, Dict[str, str], bool]:
    """Resolves local paths for a training config without EVER mutating tracked files in configs/.
    When cfg_path resides inside configs/, writes a thin runtime config to
    data/<project>/config_{acoustic,variance}.yaml instead of modifying configs/.
    """
    cfg_path = Path(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"ไฟล์ {cfg_path.name} ไม่ใช่โครงสร้าง YAML dictionary ที่ถูกต้อง (Invalid YAML mapping)")

    cfg_dir = cfg_path.parent.resolve()
    exp_name = _infer_exp_name(cfg, cfg_path)
    mode = _detect_mode(cfg, cfg_path)
    changed = False
    summary: Dict[str, str] = {}

    # 1. work_dir
    work_raw = str(cfg.get("work_dir") or "").strip()
    work_p = Path(work_raw) if work_raw else None
    if not work_raw or work_raw.startswith("/content") or (work_p and not work_p.is_absolute()):
        resolved_work = (DIFFSINGER_ROOT / "checkpoints" / exp_name).resolve()
        cfg["work_dir"] = str(resolved_work)
        changed = True
    summary["work_dir"] = str(cfg.get("work_dir", ""))

    # 2. binary_data_dir (prefer mode-specific binary_acoustic / binary_variance dirs)
    bin_raw = str(cfg.get("binary_data_dir") or "").strip()
    bin_p = Path(bin_raw) if bin_raw else None
    if not bin_raw or bin_raw.startswith("/content") or not (bin_p and bin_p.exists()):
        resolved_bin = _find_first_existing([
            cfg_dir / f"binary_{mode}",
            DIFFSINGER_ROOT / "data" / exp_name / f"binary_{mode}",
            cfg_dir / "binary",
            DIFFSINGER_ROOT / "data" / exp_name / "binary",
            DIFFSINGER_ROOT / "checkpoints" / exp_name / "binary",
        ])
        if resolved_bin is not None:
            cfg["binary_data_dir"] = str(resolved_bin)
            changed = True
        elif bin_raw.startswith("/content") or not bin_raw:
            fallback_bin = (DIFFSINGER_ROOT / "data" / exp_name / f"binary_{mode}").resolve()
            cfg["binary_data_dir"] = str(fallback_bin)
            changed = True
    summary["binary_data_dir"] = str(cfg.get("binary_data_dir", ""))

    # 3. finetune_ckpt_path
    ft_raw = str(cfg.get("finetune_ckpt_path") or "").strip()
    if ft_raw:
        resolved_ft = _resolve_checkpoint_file(
            ft_raw,
            [
                cfg_dir,
                DIFFSINGER_ROOT / "checkpoints" / "pretrain",
                DIFFSINGER_ROOT / "checkpoints" / "acoustic_pretrained",
                DIFFSINGER_ROOT / "checkpoints" / "variance_pretrained",
            ],
        )
        if resolved_ft is not None and str(resolved_ft) != ft_raw:
            cfg["finetune_ckpt_path"] = str(resolved_ft)
            changed = True
        summary["finetune_ckpt_path"] = str(cfg.get("finetune_ckpt_path", ""))

    # 4. pe_ckpt / hnsep_ckpt / vocoder_ckpt
    pe_raw = str(cfg.get("pe_ckpt") or "").strip()
    if pe_raw:
        resolved_pe = _resolve_checkpoint_file(pe_raw, [DIFFSINGER_ROOT / "checkpoints" / "rmvpe"])
        if resolved_pe is not None and str(resolved_pe) != pe_raw:
            cfg["pe_ckpt"] = str(resolved_pe)
            changed = True
        summary["pe_ckpt"] = str(cfg.get("pe_ckpt", ""))

    hn_raw = str(cfg.get("hnsep_ckpt") or "").strip()
    if hn_raw:
        resolved_hn = _resolve_checkpoint_file(hn_raw, [DIFFSINGER_ROOT / "checkpoints" / "vr"])
        if resolved_hn is not None and str(resolved_hn) != hn_raw:
            cfg["hnsep_ckpt"] = str(resolved_hn)
            changed = True

    voc_raw = str(cfg.get("vocoder_ckpt") or "").strip()
    if voc_raw:
        resolved_voc = _resolve_checkpoint_file(
            voc_raw,
            [
                DIFFSINGER_ROOT / "checkpoints" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02",
                DIFFSINGER_ROOT / "checkpoints" / "nsf_hifigan",
            ],
        )
        if resolved_voc is not None and str(resolved_voc) != voc_raw:
            cfg["vocoder_ckpt"] = str(resolved_voc)
            changed = True
        summary["vocoder_ckpt"] = str(cfg.get("vocoder_ckpt", ""))

    # 5. dictionaries
    dicts = cfg.get("dictionaries")
    if isinstance(dicts, dict):
        for lang, dpath in list(dicts.items()):
            resolved_dict = _resolve_dict_file(str(dpath), cfg_dir)
            if resolved_dict is not None and str(resolved_dict) != str(dpath):
                dicts[lang] = str(resolved_dict)
                changed = True
        summary["dictionaries"] = ", ".join(f"{k}={v}" for k, v in dicts.items())

    # 6. datasets[*].raw_data_dir
    datasets = cfg.get("datasets")
    if isinstance(datasets, list):
        resolved_raws = []
        for ds in datasets:
            if not isinstance(ds, dict):
                continue
            raw_d = str(ds.get("raw_data_dir") or "").strip()
            spk = str(ds.get("speaker") or "").strip()
            if raw_d and (raw_d.startswith("/content") or not Path(raw_d).exists()):
                cands = [
                    DIFFSINGER_ROOT / "data" / spk,
                    DIFFSINGER_ROOT / "checkpoints" / spk,
                    DIFFSINGER_ROOT / "data" / exp_name / "raw",
                ]
                found_raw = _find_first_existing(cands)
                if found_raw is not None:
                    ds["raw_data_dir"] = str(found_raw)
                    changed = True
            resolved_raws.append(f"{spk}:{ds.get('raw_data_dir', '')}")
        if resolved_raws:
            summary["datasets"] = " | ".join(resolved_raws)

    target_path = cfg_path
    if changed:
        if _is_inside_configs_dir(cfg_path):
            # Zero-Sprawl Rule: NEVER mutate tracked files inside configs/
            data_root = Path(output_data_root) if output_data_root is not None else (DIFFSINGER_ROOT / "data")
            safe_proj = _sanitize_name(exp_name)
            target_path = data_root / safe_proj / f"config_{mode}.yaml"
            try:
                rel_base = cfg_path.resolve().relative_to(DIFFSINGER_ROOT.resolve()).as_posix()
            except ValueError:
                rel_base = str(cfg_path.resolve())
            thin_cfg = {
                "base_config": [rel_base],
                "work_dir": cfg["work_dir"],
                "binary_data_dir": cfg["binary_data_dir"],
            }
            for opt_key in ("finetune_ckpt_path", "pe_ckpt", "hnsep_ckpt", "vocoder_ckpt", "dictionaries", "datasets"):
                if opt_key in cfg and cfg[opt_key]:
                    thin_cfg[opt_key] = cfg[opt_key]
            _write_yaml_atomic(target_path, thin_cfg)
            log_warn(
                f"ป้องกันการแก้ไขไฟล์ใน configs/ ({cfg_path.name}) -> สร้าง Runtime Config ที่ {target_path} แทน",
                f"Protected immutable configs/ ({cfg_path.name}) -> wrote runtime config to {target_path} instead.",
                code="DS-BATCH-ZERO-SPRAWL",
            )
        else:
            _write_yaml_atomic(cfg_path, cfg)

    return target_path, exp_name, summary, changed


def is_training_config(yaml_path: Path) -> bool:
    if yaml_path.name.lower() in IGNORE_YAML_NAMES:
        return False
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return False
        keys = set(data.keys())
        return bool(
            keys & {"binarizer_cls", "task_cls", "datasets", "binary_data_dir", "work_dir"}
        )
    except Exception:
        return False


def discover_configs(target: Path) -> List[Path]:
    if target.is_file():
        return [target.resolve()]

    top_yamls = sorted(
        list(target.glob("*.yaml")) + list(target.glob("*.yml")),
        key=lambda p: p.name.lower(),
    )
    configs = [p.resolve() for p in top_yamls if is_training_config(p)]
    if not configs:
        sub_yamls = sorted(
            list(target.glob("*/*.yaml")) + list(target.glob("*/*.yml")),
            key=lambda p: str(p).lower(),
        )
        configs = [p.resolve() for p in sub_yamls if is_training_config(p)]

    def _sort_key(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        if "acoustic" in name:
            return (0, name)
        if "variance" in name:
            return (1, name)
        return (2, name)

    return sorted(configs, key=_sort_key)


def main() -> int:
    if len(sys.argv) < 2:
        log_error(
            "กรุณาระบุพาธไฟล์ Config หรือโฟลเดอร์ที่ต้องการเทรน",
            "Please provide a config file or folder path to train.",
            code="DS-BATCH-ARG",
            fix_th="ตัวอย่าง: python scripts/train_folder_batch.py data/my_singer",
            fix_en="Example: python scripts/train_folder_batch.py data/my_singer",
        )
        return 1

    target = Path(sys.argv[1].strip().strip('"').strip("'"))
    if not target.exists():
        log_error(
            f"ไม่พบโฟลเดอร์หรือไฟล์ปลายทาง: {target}",
            f"Target folder or file not found: {target}",
            code="DS-BATCH-404",
        )
        return 1

    configs = discover_configs(target)
    if not configs:
        log_warn(
            f"ไม่พบไฟล์ config สำหรับเทรน (.yaml) ภายใน: {target}",
            f"No training config (.yaml) files found inside: {target}",
            code="DS-BATCH-EMPTY",
        )
        return 1

    print(LINE_SEP, flush=True)
    log_info(
        f"พบไฟล์ Config สำหรับเทรนทั้งหมด {len(configs)} ไฟล์ ใน: {target}",
        f"Discovered {len(configs)} training config file(s) in: {target}",
        code="DS-BATCH-SCAN",
    )
    print(LINE_SEP, flush=True)

    prepared: List[Tuple[Path, str]] = []
    for idx, cfg_path in enumerate(configs, 1):
        resolved_path, exp_name, summary, changed = resolve_and_patch_config(cfg_path)
        tag = "อัปเดตพาธจริงแล้ว / Paths resolved" if changed else "พาธจริงพร้อมใช้งาน / Ready"
        print(f"  [{idx}/{len(configs)}] 📄 {resolved_path} ({tag}) | Exp: {exp_name}", flush=True)
        for k, v in summary.items():
            if v:
                print(f"          • {k}: {v}", flush=True)
        prepared.append((resolved_path, exp_name))

    print(LINE_SEP, flush=True)
    log_info(
        f"กำลังเริ่มเทรนแบบเหมายกแฟ้มทีละรายการ ({len(prepared)} งาน)...",
        f"Starting batch folder training ({len(prepared)} job(s))...",
        code="DS-BATCH-START",
    )
    print(LINE_SEP, flush=True)

    train_script = DIFFSINGER_ROOT / "scripts" / "train.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(DIFFSINGER_ROOT)
    env["PYTHONUTF8"] = "1"
    overall_rc = 0
    for idx, (cfg_path, exp_name) in enumerate(prepared, 1):
        print(f"\n▶️ [JOB {idx}/{len(prepared)}] {cfg_path.name} (Exp: {exp_name})", flush=True)
        print(LINE_SEP, flush=True)
        cmd = [
            sys.executable,
            str(train_script),
            "--config",
            str(cfg_path),
            "--exp_name",
            exp_name,
        ]
        res = subprocess.run(cmd, cwd=str(DIFFSINGER_ROOT), env=env)
        if res.returncode != 0:
            log_error(
                f"งานที่ {idx} ({cfg_path.name}) หยุดทำงานด้วยรหัส {res.returncode}",
                f"Job {idx} ({cfg_path.name}) failed with exit code {res.returncode}",
                code="DS-BATCH-ERR",
            )
            overall_rc = res.returncode
            break
        log_ok(
            f"งานที่ {idx} ({cfg_path.name}) เทรนเสร็จสมบูรณ์!",
            f"Job {idx} ({cfg_path.name}) completed successfully!",
            code="DS-BATCH-OK",
        )

    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
