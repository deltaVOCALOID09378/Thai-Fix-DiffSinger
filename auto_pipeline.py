# -*- coding: utf-8 -*-
# ==============================================================================
# 1. วัน/เดือน/ปี (Date)       : 02/11/2569 (02 November 2026)
# 2. ชื่อไฟล์ที่ทำ (File Name)   : auto_pipeline.py
# 3. ลำดับเวอร์ชัน (Version)   : 1.2 (Bilingual Safe Exec Pipeline Edition)
# 4. เครดิตผู้สร้าง (Credit)    : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                              Original by OpenVPI DiffSinger
# 5. ตำแหน่งที่จัดวางไฟล์ (Path) : auto_pipeline.py
# 6. รายละเอียดการแก้ไขงาน    : ยกระดับมาตรฐานการแจ้งเตือนสองภาษา (Bilingual Logging) 
#                              และรับประกันเสถียรภาพเมื่อพบข้อผิดพลาดขณะทำงาน (OOM/Crash)
# ==============================================================================

import argparse
import os
import yaml
import subprocess
import sys

# บังคับใช้ UTF-8 ป้องกันปัญหาบน Windows
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def print_banner(msg):
    print("=" * 65)
    print(f" {msg} ")
    print("=" * 65)

def load_merged_config(config_path, visited=None):
    """Recursively loads a DiffSinger YAML config, merging any base_config files."""
    if visited is None:
        visited = set()
    abs_path = os.path.abspath(config_path)
    if abs_path in visited:
        return {}
    visited.add(abs_path)

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    merged = {}
    base_configs = cfg.get('base_config', [])
    if isinstance(base_configs, str):
        base_configs = [base_configs]
    for base_path in base_configs:
        if not os.path.isabs(base_path) and not os.path.exists(base_path):
            base_path = os.path.join(os.path.dirname(config_path), base_path)
        if os.path.exists(base_path):
            merged.update(load_merged_config(base_path, visited))

    merged.update(cfg)
    return merged

def detect_hardware():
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

def validate_config(config_path):
    print_banner("1. CONFIG VALIDATION (ตรวจสอบการตั้งค่า)")
    if not os.path.exists(config_path):
        print(f"[TH] ❌ [ERROR] ไม่พบไฟล์ Config ที่ระบุ: {config_path}")
        print(f"[EN] ❌ [ERROR] Config file not found: {config_path}")
        return None
    
    try:
        config = load_merged_config(config_path)
    except Exception as e:
        print(f"[TH] ❌ [ERROR] ไม่สามารถอ่านไฟล์ Config ({config_path}) ได้: {e}")
        print(f"[EN] ❌ [ERROR] Unable to parse Config file ({config_path}): {e}")
        return None

    gpu_name, vram_gb, cpu_count = detect_hardware()
    print(f"[INFO] Hardware: {gpu_name} ({vram_gb:.1f} GB VRAM) | CPU Cores: {cpu_count}")

    max_batch_frames = config.get('max_batch_frames', 50000)
    if vram_gb > 0 and vram_gb < 8.5 and max_batch_frames > 30000:
        print(f"[TH] ⚠️ [WARNING] VRAM ({vram_gb:.1f} GB) อาจไม่พอกับ max_batch_frames={max_batch_frames} (แนะนำ <= 25000)")
        print(f"[EN] ⚠️ [WARNING] Low VRAM ({vram_gb:.1f} GB) for max_batch_frames={max_batch_frames}. Consider <= 25000.")

    print("[TH] ✅ [OK] ตรวจสอบไฟล์ Config เบื้องต้นผ่านแล้ว!")
    print("[EN] ✅ [OK] Config file validation passed!")
    return config

def needs_binarization(config):
    binary_data_dir = config.get('binary_data_dir', '')
    if not binary_data_dir or not os.path.exists(binary_data_dir):
        return True
    # Check if directory is empty
    return len(os.listdir(binary_data_dir)) == 0

def run_binarize(config_path):
    print_banner("1.5. BINARIZATION (เตรียมข้อมูลก่อนเทรน)")
    cmd = [sys.executable, "scripts/binarize.py", "--config", config_path]
    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        print("[TH] ✅ [SUCCESS] การเตรียมข้อมูล (Binarize) เสร็จสมบูรณ์!")
        print("[EN] ✅ [SUCCESS] Binarization completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะ Binarize (Exit Code: {e.returncode})")
        return False

def run_training(config_path, exp_name, hparams_override=None):
    print_banner("2. TRAINING (กำลังฝึกสอนโมเดล)")
    cmd = [sys.executable, "scripts/train.py", "--config", config_path, "--exp_name", exp_name]
    if hparams_override:
        cmd.extend(["--hparams", hparams_override])
    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        print("[TH] ✅ [SUCCESS] การเทรนเสร็จสมบูรณ์!")
        print("[EN] ✅ [SUCCESS] Training process completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะเทรน (Exit Code: {e.returncode})")
        print("[TH] สรุปปัญหาที่อาจเป็นไปได้ (Possible Causes):")
        print("1. GPU Out of Memory (OOM) - แนะนำให้ลด max_batch_frames / max_batch_size ลง")
        print("2. ข้อมูลสูญหายหรือพาธไม่ถูกต้อง - ตรวจสอบ binary_data_dir อีกครั้ง")
        print("3. โค้ดหรือ Python Environment มีปัญหา (Environment/Library issues)")
        return False

def run_export(exp_name, out_dir):
    print_banner("3. ONNX EXPORT (ส่งออกไฟล์โมเดล ONNX)")
    cmd = [sys.executable, "scripts/export.py", "--exp_name", exp_name]
    if out_dir:
        cmd.extend(["--out", out_dir])
        
    print(f"[TH] 🔄 กำลังรันคำสั่ง (Executing): {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        print("[TH] ✅ [SUCCESS] การ Export เป็น ONNX เสร็จสมบูรณ์!")
        
        if not out_dir:
            out_dir = os.path.join("checkpoints", exp_name)
            
        print_banner("SUMMARY & OUTPUT (สรุปผลการทำงาน)")
        print(f"[TH] 🎉 สำเร็จ! ไฟล์ ONNX และโมเดลสำหรับ OpenUtau ถูกจัดเก็บไว้ที่:")
        print(f"[EN] 🎉 Success! ONNX and OpenUtau artifacts are saved at:")
        print(f"   >> {os.path.abspath(out_dir)} <<")
        print("[TH] สามารถนำโฟลเดอร์นี้ไปแพ็คใช้งานใน OpenUtau ได้ทันทีครับ")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะส่งออกโมเดล (Export ONNX Failed) (Exit Code: {e.returncode})")
        print("[TH] สรุปปัญหาที่อาจเป็นไปได้ (Possible Causes):")
        print("1. ไม่พบ Checkpoint (โมเดลอาจจะเทรนไม่เสร็จ หรือระบุ exp_name ผิด)")
        print("2. ไลบรารีสำหรับ ONNX ไม่ครบ (รัน pip install -r requirements-onnx.txt)")
        return False

def main():
    parser = argparse.ArgumentParser(description="DiffSinger 1-Click Pipeline (Binarize + Train + Export) by DELTA SYNTH")
    parser.add_argument("--config", type=str, default="configs/variance.yaml", help="Path to config file")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name (e.g., my_model)")
    parser.add_argument("--out", type=str, default="", help="Output directory for ONNX (optional)")
    parser.add_argument("--skip_binarize", action="store_true", help="Skip automatic binarization check")
    parser.add_argument("--skip_train", action="store_true", help="Skip training and only run export")
    parser.add_argument("--skip_export", action="store_true", help="Skip ONNX export after training")
    parser.add_argument("--no_hybrid", action="store_true", help="Disable cooperative GPU + CPU hybrid engine")
    parser.add_argument("--hparams", type=str, default="", help="Optional hparams overrides (e.g., max_batch_frames=20000)")
    
    args = parser.parse_args()
    
    config = validate_config(args.config)
    if config is None:
        sys.exit(1)

    hparams_override = args.hparams.strip()
    if args.no_hybrid:
        extra = "hybrid_cpu_gpu=false"
        hparams_override = f"{hparams_override},{extra}" if hparams_override else extra
    else:
        print("[TH] 🚀 เปิดใช้งานโหมดทำงานร่วมกัน GPU + CPU (Cooperative Hybrid Engine) จนกว่าจะแล้วเสร็จ")
        print("[EN] 🚀 Cooperative GPU + CPU Hybrid Engine enabled until completion.")

    if not args.skip_binarize and not args.skip_train and needs_binarization(config):
        print("[TH] ℹ️ ไม่พบข้อมูล Binarized จึงเริ่มขั้นตอน Binarize อัตโนมัติ...")
        print("[EN] ℹ️ Binarized data not found, running binarization automatically...")
        if not run_binarize(args.config):
            sys.exit(1)
        
    if not args.skip_train:
        if not run_training(args.config, args.exp_name, hparams_override):
            sys.exit(1)
        
    if not args.skip_export:
        if not run_export(args.exp_name, args.out):
            sys.exit(1)

if __name__ == "__main__":
    main()