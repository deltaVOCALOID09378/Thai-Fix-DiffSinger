# -*- coding: utf-8 -*-
"""
DELTA SYNTH — DiffSinger AI Training Studio v3.0.0
Universal Hardware Environment Configurator (setup_conda_envs.py)
รองรับการติดตั้งและตั้งค่าสภาพแวดล้อมสำหรับฮาร์ดแวร์ทุกประเภท:
  - NVIDIA CUDA (11.8, 12.1, 12.4, 12.6, 12.8+)
  - AMD Radeon / Intel Arc / Qualcomm บน Windows ผ่าน DirectML (torch-directml, onnxruntime-directml)
  - AMD Radeon / Instinct บน Linux / Windows ผ่าน ROCm / HIP
  - Apple Silicon (M1/M2/M3/M4) ผ่าน MPS
  - CPU Multi-Core Cooperative Boost (ทำงานร่วมกันระหว่าง CPU และการ์ดจอตั้งแต่ต้นจนจบ)
"""

import os
import sys
import platform
import subprocess

try:
    import delta_core
except ImportError:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("delta_core", os.path.join(os.path.abspath(os.path.dirname(__file__)), "delta_core.py"))
    delta_core = _ilu.module_from_spec(_spec)
    sys.modules["delta_core"] = delta_core
    _spec.loader.exec_module(delta_core)
from delta_core import MAIN_PATH, LocalPathManager, HardwareAccelerator, is_windows, is_linux, is_macos

path_mgr = LocalPathManager(MAIN_PATH)
hw_mgr = HardwareAccelerator()
conda_path = path_mgr.resolve_conda_path()


def run_cmd_base(cmd: str) -> bool:
    if is_linux() or is_macos():
        full_cmd = f'eval "$(conda shell.bash hook)" && {cmd}'
    else:
        full_cmd = cmd
    print(f"[DELTA SYNTH Setup] กำลังรันคำสั่งพื้นฐาน: {cmd}")
    try:
        subprocess.run(full_cmd, check=True, shell=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[คำเตือน] คำสั่งพื้นฐานคืนค่ารหัสข้อผิดพลาด: {e}")
        return False


def run_cmd_env(env_name: str, cmd: str) -> bool:
    if is_windows():
        full_cmd = f'"{conda_path}" activate {env_name} >nul && {cmd}'
    else:
        full_cmd = f'eval "$(conda shell.bash hook)" && "{conda_path}" activate {env_name} && {cmd}'
    print(f"[DELTA SYNTH -> {env_name}] กำลังรัน: {cmd}")
    try:
        subprocess.run(full_cmd, check=True, shell=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[คำเตือน -> {env_name}] พบข้อผิดพลาดในการรันคำสั่ง: {e}")
        return False


def recreate_conda_env(env_name: str, yml_filename: str):
    print(f"\n========================================================")
    print(f"[ขั้นตอนที่ 1] กำลังจัดเตรียมสภาพแวดล้อม Conda: {env_name}")
    print(f"========================================================")
    try:
        output = subprocess.check_output([conda_path, "env", "list"], stderr=subprocess.STDOUT).decode("utf-8", errors="ignore")
        for line in output.splitlines():
            if env_name.lower() in line.lower():
                print(f"ตรวจพบสภาพแวดล้อมเดิม {env_name} กำลังล้างเพื่อติดตั้งเวอร์ชันใหม่ที่เสถียร...")
                run_cmd_base(f'"{conda_path}" remove -n {env_name} --all --yes')
                break
    except Exception as e:
        print(f"หมายเหตุขณะตรวจสอบสภาพแวดล้อมเดิม: {e}")

    yml_path = os.path.join(MAIN_PATH, "assets", yml_filename)
    run_cmd_base(f'"{conda_path}" env create -f "{yml_path}"')


def install_universal_pytorch_and_onnx():
    """
    ตรวจจับฮาร์ดแวร์อัตโนมัติและติดตั้ง PyTorch + ONNX Runtime ที่เหมาะสมที่สุด:
    1. NVIDIA CUDA (ตรวจจาก nvidia-smi หรือ nvcc)
    2. AMD ROCm (บน Linux หรือ Windows HIP)
    3. DirectML (สำหรับการ์ดจอ AMD Radeon / Intel Arc / DX12 บน Windows)
    4. Apple Silicon MPS (บน macOS)
    5. CPU Multi-Core + DirectML Fallback
    """
    print("\n========================================================")
    print("[ขั้นตอนที่ 2] กำลังตรวจจับฮาร์ดแวร์เพื่อติดตั้งเอนจิน AI แบบไม่จำกัดฮาร์ดแวร์...")
    print("========================================================")
    hw = hw_mgr.detect_all_hardware()
    print(hw_mgr.format_hardware_summary_th("auto_hybrid"))

    common_pkgs = "pip install protobuf click psutil tqdm pyyaml customtkinter ctktooltip ez-localizr --no-warn-script-location"

    # Case 1: NVIDIA GPU detected
    if hw["cuda_available"] and not hw["rocm_available"]:
        cuda_ver = str(hw.get("cuda_version") or "12.1")
        print(f"[ตรวจพบ NVIDIA GPU] เวอร์ชัน CUDA: {cuda_ver} -> กำลังติดตั้ง PyTorch CUDA + ONNX Runtime GPU...")
        if cuda_ver.startswith("11.8"):
            torch_cmd = "pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 torchaudio==2.3.1 --extra-index-url https://download.pytorch.org/whl/cu118 --no-warn-script-location"
        elif cuda_ver.startswith("12.1"):
            torch_cmd = "pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1 --extra-index-url https://download.pytorch.org/whl/cu121 --no-warn-script-location"
        elif cuda_ver.startswith("12.4"):
            torch_cmd = "pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu124 --no-warn-script-location"
        elif cuda_ver.startswith("12.6"):
            torch_cmd = "pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu126 --no-warn-script-location"
        else:
            torch_cmd = "pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu128 --no-warn-script-location"

        run_cmd_env("difftrainerA", torch_cmd)
        run_cmd_env("difftrainerA", common_pkgs)
        run_cmd_env("difftrainerA", "pip install onnxruntime-gpu onnxruntime --no-warn-script-location")
        if is_windows():
            # ติดตั้ง DirectML เสริมไว้เพื่อให้สลับใช้ได้ทุกเมื่อ
            run_cmd_env("difftrainerA", "pip install torch-directml onnxruntime-directml --no-warn-script-location")

    # Case 2: AMD ROCm on Linux
    elif hw["rocm_available"] and is_linux():
        print("[ตรวจพบการ์ดจอ AMD ROCm บน Linux] กำลังติดตั้ง PyTorch ROCm + CPU Hybrid...")
        torch_rocm = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1 --no-warn-script-location"
        run_cmd_env("difftrainerA", torch_rocm)
        run_cmd_env("difftrainerA", common_pkgs)
        run_cmd_env("difftrainerA", "pip install onnxruntime --no-warn-script-location")

    # Case 3: Windows with AMD Radeon / Intel Arc / DirectX 12 GPU (DirectML)
    elif is_windows() and (hw["directml_available"] or not hw["cuda_available"]):
        print("[ตรวจพบระบบ Windows (AMD Radeon / Intel Arc / DirectML / CPU Hybrid)]")
        print("กำลังติดตั้ง PyTorch + torch-directml + onnxruntime-directml เพื่อให้ใช้การ์ดจอทุกค่ายร่วมกับ CPU ได้ทันที!")
        run_cmd_env("difftrainerA", "pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --no-warn-script-location")
        run_cmd_env("difftrainerA", "pip install torch-directml onnxruntime-directml --no-warn-script-location")
        run_cmd_env("difftrainerA", common_pkgs)
        run_cmd_env("difftrainerB", "pip install onnxruntime-directml --no-warn-script-location")

    # Case 4: macOS (Apple Silicon MPS / Intel Mac)
    elif is_macos():
        print("[ตรวจพบระบบ macOS] กำลังติดตั้ง PyTorch (รองรับ Apple MPS + CPU Multi-Core)...")
        run_cmd_env("difftrainerA", "pip install torch torchvision torchaudio --no-warn-script-location")
        run_cmd_env("difftrainerA", common_pkgs)
        run_cmd_env("difftrainerA", "pip install onnxruntime --no-warn-script-location")

    # Case 5: Universal CPU + Hybrid Fallback
    else:
        print("[โหมด Universal CPU + Hybrid] กำลังติดตั้ง PyTorch และไลบรารีประมวลผลขนาน...")
        run_cmd_env("difftrainerA", "pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --no-warn-script-location")
        run_cmd_env("difftrainerA", common_pkgs)
        run_cmd_env("difftrainerA", "pip install onnxruntime --no-warn-script-location")


def main():
    print("======================================================================")
    print("  DELTA SYNTH — DiffSinger AI Training Studio v3.0.0 Environment Setup")
    print("  รองรับ NVIDIA CUDA, AMD DirectML, AMD ROCm, Intel Arc และ CPU+GPU Hybrid")
    print("======================================================================")
    path_mgr.ensure_all_directories()
    recreate_conda_env("difftrainerA", "environmentA.yml")
    recreate_conda_env("difftrainerB", "environmentB.yml")
    install_universal_pytorch_and_onnx()
    if os.path.exists(path_mgr.diffsinger_dir):
        hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
    print("\n[สำเร็จ] ตั้งค่าสภาพแวดล้อม difftrainerA และ difftrainerB เสร็จสมบูรณ์!")


if __name__ == "__main__":
    main()
