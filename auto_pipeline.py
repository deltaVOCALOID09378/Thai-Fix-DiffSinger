# -*- coding: utf-8 -*-
# ==============================================================================
# 1. วัน/เดือน/ปี (Date)       : 11/12/2569 (11 December 2026)
# 2. ชื่อไฟล์ที่ทำ (File Name)   : auto_pipeline.py
# 3. ลำดับเวอร์ชัน (Version)   : 1.3 (Unified Binarize + Train + Export Edition)
# 4. เครดิตผู้สร้าง (Credit)    : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                              Original by OpenVPI DiffSinger
# 5. ตำแหน่งที่จัดวางไฟล์ (Path) : auto_pipeline.py
# 6. รายละเอียดการแก้ไขงาน    : รองรับขั้นตอน Binarize, Auto CPU/CUDA Guard, ตรวจจับโหมด Acoustic/Variance
#                              อัตโนมัติ และแก้ไขคำสั่ง Export ให้ตรงกับ scripts/export.py
# ==============================================================================

import argparse
import os
import subprocess
import sys
from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).parent.resolve()

# บังคับใช้ UTF-8 ป้องกันปัญหาบน Windows
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def print_banner(msg: str) -> None:
    print("=" * 65)
    print(f" {msg} ")
    print("=" * 65)


def get_python_executable() -> str:
    for candidate in (
        ROOT_DIR / "runtime" / "python.exe",
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def get_subprocess_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONUTF8"] = "1"
    return env


def detect_hw_hparams() -> list:
    try:
        import torch
        if not torch.cuda.is_available():
            print("[TH] ⚠️ ตรวจไม่พบการ์ดจอ CUDA -> สลับเป็นโหมด CPU FP32 อัตโนมัติ")
            print("[EN] ⚠️ No CUDA GPU detected -> Auto-switching to CPU FP32 mode")
            return ["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"]
    except Exception:
        return ["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"]
    return []


def detect_model_mode(config: dict, config_path: str) -> str:
    text = " ".join([
        str(config.get("binarizer_cls", "")),
        str(config.get("task_cls", "")),
        " ".join(str(x) for x in (config.get("base_config") or [])),
        config_path,
    ]).lower()
    if "variance" in text:
        return "variance"
    return "acoustic"


def validate_config(config_path: str, will_binarize: bool = False):
    print_banner("1. CONFIG VALIDATION (ตรวจสอบการตั้งค่า)")
    if not os.path.exists(config_path):
        print(f"[TH] ❌ [ERROR] ไม่พบไฟล์ Config ที่ระบุ: {config_path}")
        print(f"[EN] ❌ [ERROR] Config file not found: {config_path}")
        return None

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[TH] ❌ [ERROR] ไม่สามารถอ่านไฟล์ Config ({config_path}) ได้: {e}")
        print(f"[EN] ❌ [ERROR] Unable to parse Config file ({config_path}): {e}")
        return None

    binary_data_dir = config.get("binary_data_dir", "")
    if binary_data_dir and not os.path.exists(binary_data_dir) and not will_binarize:
        print(f"[TH] ❌ [ERROR] ไม่พบโฟลเดอร์ binary_data_dir ที่ระบุใน config: {binary_data_dir}")
        print("          (โปรดรันพร้อม --binarize หรือตรวจสอบพาธใน config)")
        print(f"[EN] ❌ [ERROR] binary_data_dir not found: {binary_data_dir}")
        return None

    max_batch_size = config.get("max_batch_size", 0) or 0
    if max_batch_size > 24:
        print(f"[TH] ⚠️ [WARNING] max_batch_size ใน config มีค่า {max_batch_size} ซึ่งอาจทำให้เกิด GPU OOM ได้")
        print("          (แนะนำให้ปรับลดลงเหลือประมาณ 12-16 หาก VRAM ไม่พอ)")
        print(f"[EN] ⚠️ [WARNING] High max_batch_size ({max_batch_size}) may cause GPU OOM.")

    print("[TH] ✅ [OK] ตรวจสอบไฟล์ Config เบื้องต้นผ่านแล้ว!")
    print("[EN] ✅ [OK] Config file validation passed!")
    return config


def run_binarize(py_exe: str, config_path: str, reset: bool = False, hw_hparams: list = None) -> bool:
    print_banner("1.5. BINARIZATION (กำลังสกัดข้อมูล Binary)")
    cmd = [py_exe, "scripts/binarize.py", "--config", config_path]
    if reset:
        cmd.append("--reset")
    if hw_hparams:
        cmd.extend(hw_hparams)
    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")
    try:
        subprocess.run(cmd, cwd=str(ROOT_DIR), env=get_subprocess_env(), check=True)
        print("[TH] ✅ [SUCCESS] การสกัดข้อมูล Binary เสร็จสมบูรณ์!")
        print("[EN] ✅ [SUCCESS] Binarization completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] Binarization ล้มเหลว (Exit Code: {e.returncode})")
        return False


def run_training(py_exe: str, config_path: str, exp_name: str, reset: bool = False, hw_hparams: list = None) -> bool:
    print_banner("2. TRAINING (กำลังฝึกสอนโมเดล)")
    cmd = [py_exe, "scripts/train.py", "--config", config_path, "--exp_name", exp_name]
    if reset:
        cmd.append("--reset")
    if hw_hparams:
        cmd.extend(hw_hparams)
    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")

    try:
        subprocess.run(cmd, cwd=str(ROOT_DIR), env=get_subprocess_env(), check=True)
        print("[TH] ✅ [SUCCESS] การเทรนเสร็จสมบูรณ์!")
        print("[EN] ✅ [SUCCESS] Training process completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะเทรน (Exit Code: {e.returncode})")
        print("[TH] สรุปปัญหาที่อาจเป็นไปได้ (Possible Causes):")
        print("1. GPU Out of Memory (OOM) - แนะนำให้ลด max_batch_size ลง")
        print("2. ข้อมูลสูญหายหรือพาธไม่ถูกต้อง - ตรวจสอบ binary_data_dir อีกครั้ง")
        print("3. โค้ดหรือ Python Environment มีปัญหา (Environment/Library issues)")
        return False


def run_export(py_exe: str, mode: str, exp_name: str, out_dir: str) -> bool:
    print_banner("3. ONNX EXPORT (ส่งออกไฟล์โมเดล ONNX)")
    cmd = [py_exe, "scripts/export.py", mode, "--exp", exp_name]
    if out_dir:
        cmd.extend(["--out", out_dir])

    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")

    try:
        subprocess.run(cmd, cwd=str(ROOT_DIR), env=get_subprocess_env(), check=True)
        print("[TH] ✅ [SUCCESS] การ Export เป็น ONNX เสร็จสมบูรณ์!")

        if not out_dir:
            out_dir = os.path.join("artifacts", exp_name)

        print_banner("SUMMARY & OUTPUT (สรุปผลการทำงาน)")
        print("[TH] 🎉 สำเร็จ! ไฟล์ ONNX และโมเดลสำหรับ OpenUtau ถูกจัดเก็บไว้ที่:")
        print("[EN] 🎉 Success! ONNX and OpenUtau artifacts are saved at:")
        print(f"   >> {os.path.abspath(out_dir)} <<")
        print("[TH] สามารถนำโฟลเดอร์นี้ไปแพ็คใช้งานใน OpenUtau ได้ทันทีครับ")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะส่งออกโมเดล (Export ONNX Failed) (Exit Code: {e.returncode})")
        print("[TH] สรุปปัญหาที่อาจเป็นไปได้ (Possible Causes):")
        print("1. ไม่พบ Checkpoint (โมเดลอาจจะเทรนไม่เสร็จ หรือระบุ exp_name ผิด)")
        print("2. ไลบรารีสำหรับ ONNX ไม่ครบ (รัน pip install -r requirements-onnx.txt)")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="DiffSinger 1-Click Pipeline (Binarize + Train + Export) by DELTA SYNTH")
    parser.add_argument("--config", type=str, default="configs/variance.yaml", help="Path to config file")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name (e.g., my_model)")
    parser.add_argument("--out", type=str, default="", help="Output directory for ONNX (optional)")
    parser.add_argument("--mode", choices=["auto", "acoustic", "variance"], default="auto", help="Model mode for export")
    parser.add_argument("--binarize", action="store_true", help="Run binarization before training")
    parser.add_argument("--reset", action="store_true", help="Reset binary_data_dir / training checkpoints")
    parser.add_argument("--skip_train", action="store_true", help="Skip training step")
    parser.add_argument("--skip_export", action="store_true", help="Skip ONNX export step")

    args = parser.parse_args()

    config = validate_config(args.config, will_binarize=args.binarize)
    if config is None:
        sys.exit(1)

    py_exe = get_python_executable()
    hw_hparams = detect_hw_hparams()
    mode = detect_model_mode(config, args.config) if args.mode == "auto" else args.mode

    if args.binarize:
        if not run_binarize(py_exe, args.config, reset=args.reset, hw_hparams=hw_hparams):
            sys.exit(1)

    if not args.skip_train:
        if not run_training(py_exe, args.config, args.exp_name, reset=args.reset, hw_hparams=hw_hparams):
            sys.exit(1)

    if not args.skip_export:
        if not run_export(py_exe, mode, args.exp_name, args.out):
            sys.exit(1)


if __name__ == "__main__":
    main()
