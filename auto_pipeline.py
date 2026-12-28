# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: auto_pipeline.py
# Version: 1.3
# Target Folder: root/
# Purpose: 1-Click DiffSinger Pipeline (Config Validation -> Binarize -> Train -> ONNX Export) with Bilingual Diagnostics.
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: OpenVPI DiffSinger & DELTA SYNTH
# ==============================================================================

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.bilingual_logger import (
    ensure_utf8_stdio,
    log_error,
    log_exception,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()

REQUIRED_BINARY_FILES: Tuple[str, ...] = (
    "train.data",
    "train.meta",
    "valid.data",
    "valid.meta",
)


def _deep_override(base: dict, override: dict) -> dict:
    """Recursively merges override into base without crashing on scalar-to-dict changes."""
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_override(base[key], val)
        else:
            base[key] = val
    return base


def _resolve_path(path_like: str | Path, base_dir: Optional[Path] = None) -> Path:
    """Resolves a config/data path using utils.hparams.resolve_repo_path or local fallback."""
    try:
        from utils.hparams import resolve_repo_path
        return resolve_repo_path(path_like, base_dir=base_dir)
    except (ImportError, AttributeError):
        p = Path(path_like)
        if p.is_absolute():
            return p
        if base_dir is not None and (base_dir / p).exists():
            return (base_dir / p).resolve()
        if p.exists():
            return p.resolve()
        return (REPO_ROOT / p).resolve()


def print_banner(msg: str) -> None:
    print("=" * 65, flush=True)
    print(f" {msg} ", flush=True)
    print("=" * 65, flush=True)


def load_merged_config(config_path: str | Path, visited: Optional[set] = None) -> dict:
    """Recursively loads a DiffSinger YAML config, deep-merging any base_config files."""
    if visited is None:
        try:
            from utils.hparams import load_config_chain
            return load_config_chain(config_path)
        except (ImportError, AttributeError):
            visited = set()

    resolved = _resolve_path(config_path)
    abs_path = str(resolved)
    if abs_path in visited:
        return {}
    visited.add(abs_path)

    with open(resolved, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"YAML root must be a mapping in {resolved}")

    merged: dict = {}
    base_configs = cfg.get("base_config", [])
    if isinstance(base_configs, str):
        base_configs = [base_configs]
    elif not isinstance(base_configs, list):
        base_configs = []

    for base_entry in base_configs:
        if not base_entry:
            continue
        base_resolved = _resolve_path(base_entry, base_dir=resolved.parent)
        if base_resolved.exists():
            _deep_override(merged, load_merged_config(base_resolved, visited))

    _deep_override(merged, cfg)
    return merged


def detect_hardware() -> Tuple[str, float, int]:
    """Detects available GPU VRAM (GB) and CPU count for safe training defaults."""
    vram_gb = 0.0
    gpu_name = "CPU Only"
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            gpu_name = props.name
    except Exception:
        pass
    cpu_count = os.cpu_count() or 2
    return gpu_name, vram_gb, cpu_count


def build_hparams_override(hparams_str: str = "", no_hybrid: bool = False) -> str:
    """Builds a valid --hparams override string with safe Python-compatible boolean casing."""
    cleaned = (hparams_str or "").strip().strip(",")
    if no_hybrid:
        extra = "hybrid_cpu_gpu=False"
        return f"{cleaned},{extra}" if cleaned else extra
    return cleaned


def detect_export_mode(config: Optional[Dict] = None, exp_name: str = "") -> str:
    """Detects whether an experiment is 'acoustic' or 'variance' for scripts/export.py."""
    cfg = config
    if cfg is None and exp_name:
        ckpt_cfg = REPO_ROOT / "checkpoints" / exp_name / "config.yaml"
        if ckpt_cfg.is_file():
            try:
                cfg = load_merged_config(ckpt_cfg)
            except Exception:
                cfg = {}

    if isinstance(cfg, dict):
        task_cls = str(cfg.get("task_cls", "")).lower()
        binarizer_cls = str(cfg.get("binarizer_cls", "")).lower()
        combined = f"{task_cls} {binarizer_cls}"
        if "acoustic" in combined:
            return "acoustic"
        if "variance" in combined:
            return "variance"

    exp_lower = (exp_name or "").lower()
    if "acoustic" in exp_lower or exp_lower.endswith("_aco"):
        return "acoustic"
    if "variance" in exp_lower or exp_lower.endswith("_var"):
        return "variance"
    return "variance"


def build_export_command(
    exp_name: str,
    out_dir: str = "",
    config: Optional[Dict] = None,
    python_exe: Optional[str] = None,
) -> List[str]:
    """Constructs the valid scripts/export.py CLI command: <acoustic|variance> --exp <exp_name>."""
    mode = detect_export_mode(config=config, exp_name=exp_name)
    export_script = str(REPO_ROOT / "scripts" / "export.py")
    cmd = [python_exe or sys.executable, export_script, mode, "--exp", exp_name]
    if out_dir:
        cmd.extend(["--out", str(out_dir)])
    return cmd


def _build_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def validate_config(config_path: str | Path) -> Optional[dict]:
    print_banner("1. CONFIG VALIDATION (ตรวจสอบการตั้งค่า)")
    resolved_cfg = _resolve_path(config_path)
    if not resolved_cfg.is_file():
        log_error(
            f"ไม่พบไฟล์ Config ที่ระบุ: {config_path}",
            f"Config file not found: {config_path}",
            code="DS-PIPE-CFG-404",
            fix_th="ตรวจสอบพาธใน --config หรือสร้างไฟล์ Config ประจำโปรเจกต์ที่ data/<project>/config_{acoustic,variance}.yaml",
            fix_en="Verify the --config path or generate a per-project config under data/<project>/config_{acoustic,variance}.yaml.",
        )
        return None

    try:
        config = load_merged_config(resolved_cfg)
    except Exception as exc:
        log_exception(
            exc,
            f"ไม่สามารถอ่านหรือรวมไฟล์ Config ({resolved_cfg}) ได้",
            f"Unable to parse or resolve Config file ({resolved_cfg})",
            code="DS-PIPE-CFG-PARSE",
            fix_th="ตรวจสอบรูปแบบ YAML และการอ้างอิง base_config ภายในไฟล์ให้ถูกต้อง",
            fix_en="Check YAML syntax and base_config references in the config file.",
            show_traceback=False,
        )
        return None

    gpu_name, vram_gb, cpu_count = detect_hardware()
    log_info(
        f"ฮาร์ดแวร์ที่ตรวจพบ: {gpu_name} ({vram_gb:.1f} GB VRAM) | CPU: {cpu_count} คอร์",
        f"Detected hardware: {gpu_name} ({vram_gb:.1f} GB VRAM) | CPU Cores: {cpu_count}",
        code="DS-PIPE-HW",
    )

    max_batch_frames = config.get("max_batch_frames", 50000)
    if isinstance(max_batch_frames, (int, float)) and 0 < vram_gb < 8.5 and max_batch_frames > 30000:
        log_warn(
            f"VRAM ({vram_gb:.1f} GB) อาจไม่พอกับ max_batch_frames={max_batch_frames}",
            f"Low VRAM ({vram_gb:.1f} GB) for max_batch_frames={max_batch_frames}.",
            code="DS-PIPE-VRAM",
            fix_th="แนะนำให้ลด max_batch_frames <= 25000 หรือเปิดใช้งานโหมด Hybrid Engine (ค่าเริ่มต้น)",
            fix_en="Consider lowering max_batch_frames <= 25000 or keeping Cooperative Hybrid Engine enabled.",
        )

    log_ok(
        f"ตรวจสอบไฟล์ Config ผ่านแล้ว: {resolved_cfg}",
        f"Config validation passed: {resolved_cfg}",
        code="DS-PIPE-CFG-OK",
    )
    return config


def needs_binarization(config: dict) -> bool:
    """Returns True unless all 4 required binary files (train/valid .data/.meta) exist and are non-empty."""
    binary_data_dir = str(config.get("binary_data_dir") or "").strip()
    if not binary_data_dir:
        return True

    bin_path = Path(binary_data_dir)
    if not bin_path.is_absolute():
        if bin_path.is_dir():
            bin_path = bin_path.resolve()
        else:
            bin_path = (REPO_ROOT / bin_path).resolve()

    if not bin_path.is_dir():
        return True

    for fname in REQUIRED_BINARY_FILES:
        fpath = bin_path / fname
        if not fpath.is_file():
            return True
        try:
            if fpath.stat().st_size <= 0:
                return True
        except OSError:
            return True
    return False


def run_binarize(config_path: str | Path, hparams_override: Optional[str] = None) -> bool:
    print_banner("1.5. BINARIZATION (เตรียมข้อมูลก่อนเทรน)")
    resolved_cfg = _resolve_path(config_path)
    binarize_script = str(REPO_ROOT / "scripts" / "binarize.py")
    cmd = [sys.executable, binarize_script, "--config", str(resolved_cfg)]
    if hparams_override:
        cmd.extend(["--hparams", hparams_override])

    log_info(
        f"กำลังรันคำสั่ง Binarize: {' '.join(cmd)}",
        f"Executing binarization command: {' '.join(cmd)}",
        code="DS-PIPE-BIN-RUN",
    )
    try:
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=_build_subprocess_env())
        log_ok(
            "การเตรียมข้อมูล (Binarize) เสร็จสมบูรณ์!",
            "Binarization completed successfully!",
            code="DS-PIPE-BIN-OK",
        )
        return True
    except subprocess.CalledProcessError as exc:
        log_error(
            f"เกิดข้อผิดพลาดขณะ Binarize (Exit Code: {exc.returncode})",
            f"Binarization failed (Exit Code: {exc.returncode})",
            code="DS-PIPE-BIN-ERR",
            fix_th="ตรวจสอบไฟล์ transcriptions.csv, พจนานุกรมใน dictionaries/ และลองรันพร้อม --hparams binarization_args.num_workers=0",
            fix_en="Verify transcriptions.csv, dictionary paths in dictionaries/, or retry with --hparams binarization_args.num_workers=0.",
        )
        return False


def run_training(config_path: str | Path, exp_name: str, hparams_override: Optional[str] = None) -> bool:
    print_banner("2. TRAINING (กำลังฝึกสอนโมเดล)")
    resolved_cfg = _resolve_path(config_path)
    train_script = str(REPO_ROOT / "scripts" / "train.py")
    cmd = [sys.executable, train_script, "--config", str(resolved_cfg), "--exp_name", exp_name]
    if hparams_override:
        cmd.extend(["--hparams", hparams_override])

    log_info(
        f"กำลังรันคำสั่งเทรน: {' '.join(cmd)}",
        f"Executing training command: {' '.join(cmd)}",
        code="DS-PIPE-TRN-RUN",
    )
    try:
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=_build_subprocess_env())
        log_ok(
            "การเทรนเสร็จสมบูรณ์!",
            "Training completed successfully!",
            code="DS-PIPE-TRN-OK",
        )
        return True
    except subprocess.CalledProcessError as exc:
        log_error(
            f"เกิดข้อผิดพลาดขณะเทรน (Exit Code: {exc.returncode})",
            f"Training failed (Exit Code: {exc.returncode})",
            code="DS-PIPE-TRN-ERR",
            fix_th="1) หาก VRAM เต็มให้ลด max_batch_frames/max_batch_size 2) ตรวจสอบว่า binary_data_dir มี train.data/valid.data ครบ 3) ตรวจสอบ environment ของ PyTorch",
            fix_en="1) Lower max_batch_frames/max_batch_size on OOM; 2) Verify train.data/valid.data in binary_data_dir; 3) Check PyTorch/Lightning dependencies.",
        )
        return False


def run_export(exp_name: str, out_dir: str = "", config: Optional[Dict] = None) -> bool:
    print_banner("3. ONNX EXPORT (ส่งออกไฟล์โมเดล ONNX)")
    cmd = build_export_command(exp_name=exp_name, out_dir=out_dir, config=config)
    log_info(
        f"กำลังรันคำสั่งส่งออก ONNX: {' '.join(cmd)}",
        f"Executing ONNX export command: {' '.join(cmd)}",
        code="DS-PIPE-EXP-RUN",
    )

    try:
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=_build_subprocess_env())
        resolved_out = out_dir or str(REPO_ROOT / "artifacts" / exp_name)
        print_banner("SUMMARY & OUTPUT (สรุปผลการทำงาน)")
        log_ok(
            f"ส่งออกเป็น ONNX เสร็จสมบูรณ์! ไฟล์สำหรับ OpenUtau ถูกเก็บไว้ที่: {os.path.abspath(resolved_out)}",
            f"ONNX export completed! OpenUtau artifacts are saved at: {os.path.abspath(resolved_out)}",
            code="DS-PIPE-EXP-OK",
        )
        return True
    except subprocess.CalledProcessError as exc:
        log_error(
            f"เกิดข้อผิดพลาดขณะส่งออกโมเดล ONNX (Exit Code: {exc.returncode})",
            f"ONNX export failed (Exit Code: {exc.returncode})",
            code="DS-PIPE-EXP-ERR",
            fix_th="1) ตรวจสอบว่ามี Checkpoint ใน checkpoints/<exp_name>/ 2) ตรวจสอบว่าติดตั้ง onnx/onnxruntime ครบแล้ว",
            fix_en="1) Ensure checkpoints/<exp_name>/ contains a trained .ckpt; 2) Verify onnx/onnxruntime packages are installed.",
        )
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DiffSinger 1-Click Pipeline (Binarize + Train + Export) by DELTA SYNTH"
    )
    parser.add_argument("--config", type=str, default="configs/variance.yaml", help="Path to config file")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name (e.g., my_model)")
    parser.add_argument("--out", type=str, default="", help="Output directory for ONNX (optional)")
    parser.add_argument("--skip_binarize", action="store_true", help="Skip automatic binarization check")
    parser.add_argument("--skip_train", action="store_true", help="Skip training and only run export")
    parser.add_argument("--skip_export", action="store_true", help="Skip ONNX export after training")
    parser.add_argument("--no_hybrid", action="store_true", help="Disable cooperative GPU + CPU hybrid engine")
    parser.add_argument(
        "--hparams",
        type=str,
        default="",
        help="Optional hparams overrides (e.g., max_batch_frames=20000)",
    )

    args = parser.parse_args()

    config = validate_config(args.config)
    if config is None:
        return 1

    hparams_override = build_hparams_override(args.hparams, no_hybrid=args.no_hybrid)
    if args.no_hybrid:
        log_info(
            "ปิดใช้งานโหมด Hybrid Engine ตามคำสั่ง (--no_hybrid -> hybrid_cpu_gpu=False)",
            "Cooperative Hybrid Engine disabled by flag (--no_hybrid -> hybrid_cpu_gpu=False).",
            code="DS-PIPE-HYBRID",
        )
    else:
        log_info(
            "เปิดใช้งานโหมดทำงานร่วมกัน GPU + CPU (Cooperative Hybrid Engine) จนกว่าจะแล้วเสร็จ",
            "Cooperative GPU + CPU Hybrid Engine enabled until completion.",
            code="DS-PIPE-HYBRID",
        )

    if not args.skip_binarize and not args.skip_train and needs_binarization(config):
        log_info(
            "ไม่พบข้อมูล Binarized ที่สมบูรณ์ (train/valid .data/.meta) -> เริ่มขั้นตอน Binarize อัตโนมัติ",
            "Complete binarized data (train/valid .data/.meta) not found -> running binarization automatically.",
            code="DS-PIPE-BIN-AUTO",
        )
        if not run_binarize(args.config, hparams_override=hparams_override or None):
            return 1

    if not args.skip_train:
        if not run_training(args.config, args.exp_name, hparams_override or None):
            return 1

    if not args.skip_export:
        if not run_export(args.exp_name, args.out, config=config):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())