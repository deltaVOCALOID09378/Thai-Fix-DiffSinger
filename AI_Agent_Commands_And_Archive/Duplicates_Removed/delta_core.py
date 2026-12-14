# -*- coding: utf-8 -*-
"""
DELTA SYNTH — DiffSinger AI Training Studio (Universal Hardware & Local System Core)
Version: 3.0.0
Architecture:
  1. HardwareAccelerator: Multi-Backend Compute Engine (CUDA, DirectML, ROCm/HIP, MPS, XPU, CPU+GPU Hybrid)
  2. LocalPathManager: Deterministic Local DiffSinger Directory & Tool Path Orchestrator
  3. ThaiErrorDiagnostics: Comprehensive Thai Error Root-Cause & Auto-Remedy Engine
  4. ThaiTutorialGuide: Detailed Thai Usage Manual & Field-by-Field Input Examples
"""

import os
import sys
import re
import csv
import json
import yaml
import shutil
import platform
import subprocess
import traceback
from contextlib import contextmanager
from datetime import datetime

APP_NAME = "DELTA SYNTH — DiffSinger AI Training Studio"
APP_VERSION = "3.0.0"
APP_RELEASE_DATE = "2026-10-22"

MAIN_PATH = os.path.abspath(os.path.dirname(__file__))


def is_windows() -> bool:
    return sys.platform.startswith("win")


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def is_macos() -> bool:
    return sys.platform.startswith("darwin")


@contextmanager
def safe_chdir(target_path: str):
    """Context manager that safely changes working directory and always restores MAIN_PATH."""
    prev_cwd = os.getcwd()
    try:
        if target_path and os.path.exists(target_path):
            os.chdir(target_path)
        yield
    finally:
        try:
            os.chdir(MAIN_PATH)
        except Exception:
            try:
                os.chdir(prev_cwd)
            except Exception:
                pass


class LocalPathManager:
    """
    ระบบบริหารจัดการและระบุโฟลเดอร์สำหรับ Local DiffSinger AI อย่างครบวงจร
    ป้องกันปัญหา Path ผิดพลาด, โฟลเดอร์หาย, หรือ Working Directory ค้างในโฟลเดอร์ย่อย
    """

    def __init__(self, base_path: str = MAIN_PATH):
        self.base_path = os.path.abspath(base_path)
        self.assets_dir = os.path.join(self.base_path, "assets")
        self.strings_dir = os.path.join(self.base_path, "strings")
        self.raw_data_dir = os.path.join(self.base_path, "raw_data")
        self.diffsinger_db_dir = os.path.join(self.raw_data_dir, "diffsinger_db")
        self.backup_dir = os.path.join(self.base_path, "backups", "raw_data_backup")
        self.logs_dir = os.path.join(self.base_path, "logs")

        # Tool directories
        if os.path.exists(os.path.join(self.base_path, "scripts", "train.py")) and not os.path.exists(os.path.join(self.base_path, "DiffSinger", "scripts", "train.py")):
            self.diffsinger_dir = self.base_path
        else:
            self.diffsinger_dir = os.path.join(self.base_path, "DiffSinger")
        self.diffsinger_data_dir = os.path.join(self.diffsinger_dir, "data")
        self.diffsinger_ckpts_dir = os.path.join(self.diffsinger_dir, "checkpoints")
        self.diffsinger_configs_dir = os.path.join(self.diffsinger_dir, "configs")
        self.diffsinger_dicts_dir = os.path.join(self.diffsinger_dir, "dictionaries")
        self.diffsinger_scripts_dir = os.path.join(self.diffsinger_dir, "scripts")
        self.rmvpe_dir = os.path.join(self.diffsinger_ckpts_dir, "rmvpe")
        self.some_ckpt_dir = os.path.join(self.diffsinger_ckpts_dir, "SOME")

        self.converter_dir = os.path.join(self.base_path, "nnsvs-db-converter")
        self.some_dir = os.path.join(self.base_path, "SOME")
        self.openutau_export_dir = os.path.join(self.base_path, "exported_singers")

        # Key configuration files
        self.guisettings_file = os.path.join(self.assets_dir, "guisettings.yaml")
        self.theme_file = os.path.join(self.assets_dir, "ds_gui.json")
        self.db_converter_config_file = os.path.join(self.base_path, "db_converter_config.yaml")
        self.langloader_file = os.path.join(self.diffsinger_dicts_dir, "langloader.yaml")
        self.merged_file = os.path.join(self.diffsinger_dicts_dir, "merged.yaml")
        self.custom_dict_file = os.path.join(self.diffsinger_dicts_dir, "custom_dict.txt")
        self.acoustic_config_file = os.path.join(self.diffsinger_configs_dir, "acoustic.yaml")
        self.variance_config_file = os.path.join(self.diffsinger_configs_dir, "variance.yaml")
        self.base_config_file = os.path.join(self.diffsinger_configs_dir, "base.yaml")
        self.lang_sample_json = os.path.join(self.converter_dir, "lang.sample.json")

    def resolve_conda_path(self) -> str:
        """ค้นหาพาธของ Conda ในระบบอย่างแม่นยำ รองรับทั้ง Miniconda ในโปรเจกต์และในระบบ"""
        username = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        if is_windows():
            candidates = [
                os.path.join(self.base_path, "miniconda", "condabin", "conda.bat"),
                os.path.join(self.base_path, "miniconda3", "condabin", "conda.bat"),
                os.path.join("C:", os.sep, "ProgramData", "miniconda3", "condabin", "conda.bat"),
                os.path.join("C:", os.sep, "ProgramData", "anaconda3", "condabin", "conda.bat"),
                os.path.join("C:", os.sep, "Users", username, "miniconda3", "condabin", "conda.bat"),
                os.path.join("C:", os.sep, "Users", username, "anaconda3", "condabin", "conda.bat"),
                os.path.join(os.path.expanduser("~"), "miniconda3", "condabin", "conda.bat"),
                os.path.join(os.path.expanduser("~"), "anaconda3", "condabin", "conda.bat"),
            ]
        elif is_macos():
            candidates = [
                os.path.join(self.base_path, "miniconda", "etc", "profile.d", "conda.sh"),
                "/opt/miniconda3/etc/profile.d/conda.sh",
                "/opt/anaconda3/etc/profile.d/conda.sh",
                os.path.join(os.path.expanduser("~"), "miniconda3", "etc", "profile.d", "conda.sh"),
                os.path.join(os.path.expanduser("~"), "anaconda3", "etc", "profile.d", "conda.sh"),
            ]
        else:
            candidates = [
                os.path.join(self.base_path, "miniconda", "etc", "profile.d", "conda.sh"),
                os.path.join("/home", username, "miniconda3", "etc", "profile.d", "conda.sh"),
                os.path.join("/home", username, "anaconda3", "etc", "profile.d", "conda.sh"),
                os.path.join(os.path.expanduser("~"), "miniconda3", "etc", "profile.d", "conda.sh"),
                os.path.join(os.path.expanduser("~"), "anaconda3", "etc", "profile.d", "conda.sh"),
                "/opt/conda/etc/profile.d/conda.sh",
            ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return "conda"

    def ensure_all_directories(self) -> dict:
        """
        สร้างและตรวจสอบโครงสร้างโฟลเดอร์และไฟล์ตั้งต้นทั้งหมดของระบบ Local DiffSinger AI
        คืนค่ารายงานสถานะภาษาไทยเพื่อแสดงใน UI
        """
        created_dirs = []
        created_files = []

        required_dirs = [
            self.assets_dir,
            self.strings_dir,
            self.raw_data_dir,
            self.diffsinger_db_dir,
            self.backup_dir,
            self.logs_dir,
            self.diffsinger_dir,
            self.diffsinger_data_dir,
            self.diffsinger_ckpts_dir,
            self.diffsinger_configs_dir,
            self.diffsinger_dicts_dir,
            self.diffsinger_scripts_dir,
            self.rmvpe_dir,
            self.some_ckpt_dir,
            self.converter_dir,
            self.some_dir,
            self.openutau_export_dir,
        ]

        for d in required_dirs:
            if not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
                created_dirs.append(os.path.relpath(d, self.base_path))

        # 1. Ensure guisettings.yaml defaults to Thai (TH-th)
        if not os.path.exists(self.guisettings_file):
            default_gui = {
                "lang": "TH-th",
                "hardware_mode": "auto_hybrid",
                "auto_backup_raw": True,
                "fullscreen_mode": True,
                "cpu_threads": max(2, (os.cpu_count() or 4)),
            }
            with open(self.guisettings_file, "w", encoding="utf-8") as f:
                yaml.dump(default_gui, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            created_files.append("assets/guisettings.yaml")

        # 2. Ensure db_converter_config.yaml
        if not os.path.exists(self.db_converter_config_file):
            converter_config = {
                "use_cents": True,
                "time_step": 0.005,
                "f0_min": 40,
                "f0_max": 1200,
                "audio_sample_rate": 44100,
                "voicing_treshold_midi": 0.45,
                "voicing_treshold_breath": 0.6,
                "breath_window_size": 0.05,
                "breath_min_length": 0.1,
                "breath_db_threshold": -60,
                "breath_centroid_treshold": 2000,
                "max-length-relaxation-factor": 0.1,
                "pitch-extractor": "parselmouth",
                "write_label": "htk",
            }
            with open(self.db_converter_config_file, "w", encoding="utf-8") as f:
                yaml.dump(converter_config, f, default_flow_style=False, sort_keys=False)
            created_files.append("db_converter_config.yaml")

        # 3. Ensure DiffSinger/dictionaries/langloader.yaml & merged.yaml & custom_dict.txt
        if not os.path.exists(self.custom_dict_file):
            sample_phonemes = [
                "a\ta", "i\ti", "u\tu", "e\te", "o\to",
                "k\tk", "kh\tkh", "ng\tng", "ch\tch", "s\ts",
                "t\tt", "th\tth", "n\tn", "p\tp", "ph\tph",
                "m\tm", "y\ty", "r\tr", "l\tl", "w\tw", "h\th",
            ]
            with open(self.custom_dict_file, "w", encoding="utf-8") as f:
                f.write("\n".join(sample_phonemes) + "\n")
            created_files.append("DiffSinger/dictionaries/custom_dict.txt")

        if not os.path.exists(self.merged_file):
            default_merged = {
                "merged_phoneme_groups": [
                    ["a", "th/a", "en/aa", "ja/a"],
                    ["i", "th/i", "en/iy", "ja/i"],
                    ["u", "th/u", "en/uw", "ja/u"],
                    ["e", "th/e", "en/eh", "ja/e"],
                    ["o", "th/o", "en/ow", "ja/o"],
                ]
            }
            with open(self.merged_file, "w", encoding="utf-8") as f:
                yaml.dump(default_merged, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            created_files.append("DiffSinger/dictionaries/merged.yaml")

        if not os.path.exists(self.langloader_file):
            default_langloader = {
                "dictionaries": {
                    "other": "dictionaries/custom_dict.txt",
                },
                "extra_phonemes": ["AP", "SP", "pau", "sil", "br"],
                "merge_list": "merged.yaml",
            }
            with open(self.langloader_file, "w", encoding="utf-8") as f:
                yaml.dump(default_langloader, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            created_files.append("DiffSinger/dictionaries/langloader.yaml")

        # 4. Ensure default DiffSinger configs if not yet downloaded
        if not os.path.exists(self.base_config_file):
            default_base = {
                "audio_sample_rate": 44100,
                "hop_size": 512,
                "fft_size": 2048,
                "win_size": 2048,
                "f0_min": 40,
                "f0_max": 1600,
                "pe": "rmvpe",
                "pe_ckpt": "checkpoints/rmvpe/model.pt",
                "vocoder": "NsfHifiGAN",
                "vocoder_ckpt": "checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt",
            }
            with open(self.base_config_file, "w", encoding="utf-8") as f:
                yaml.dump(default_base, f, default_flow_style=False, sort_keys=False)
            created_files.append("DiffSinger/configs/base.yaml")

        if not os.path.exists(self.acoustic_config_file):
            default_aco = {
                "base_config": ["configs/base.yaml"],
                "task_cls": "training.acoustic_task.AcousticTask",
                "audio_sample_rate": 44100,
                "hop_size": 512,
                "binary_data_dir": "checkpoints/acoustic/binary",
                "datasets": [],
                "dictionaries": {"other": "dictionaries/custom_dict.txt"},
                "extra_phonemes": ["AP", "SP", "pau"],
                "merged_phoneme_groups": [],
                "num_spk": 1,
                "use_spk_id": False,
                "num_lang": 1,
                "use_lang_id": False,
                "main_loss_type": "l1",
                "diff_accelerator": "unipc",
                "hnsep": "world",
                "use_key_shift_embed": True,
                "use_speed_embed": True,
                "use_energy_embed": False,
                "use_breathiness_embed": False,
                "use_tension_embed": False,
                "use_voicing_embed": False,
                "augmentation_args": {
                    "random_pitch_shifting": {"enabled": True, "range": [-5.0, 5.0], "scale": 0.75},
                    "random_time_stretching": {"enabled": True, "range": [0.5, 2.0], "scale": 0.75},
                },
                "backbone_type": "lynxnet",
                "backbone_args": {
                    "num_channels": 1024,
                    "num_layers": 6,
                    "kernel_size": 31,
                    "dropout_rate": 0.0,
                    "strong_cond": True,
                    "dilation_cycle_length": 4,
                },
                "tension_smooth_width": 0.06,
                "voicing_smooth_width": 0.06,
                "breathiness_smooth_width": 0.06,
                "energy_smooth_width": 0.06,
                "max_batch_size": 9,
                "val_check_interval": 2000,
                "max_updates": 160000,
                "num_sanity_val_steps": 1,
                "pl_trainer_accelerator": "auto",
                "pl_trainer_devices": "auto",
                "pl_trainer_precision": "16-mixed",
                "ds_workers": max(2, min(8, (os.cpu_count() or 4) // 2)),
            }
            with open(self.acoustic_config_file, "w", encoding="utf-8") as f:
                yaml.dump(default_aco, f, default_flow_style=False, sort_keys=False)
            created_files.append("DiffSinger/configs/acoustic.yaml")

        if not os.path.exists(self.variance_config_file):
            default_var = {
                "base_config": ["configs/base.yaml"],
                "task_cls": "training.variance_task.VarianceTask",
                "audio_sample_rate": 44100,
                "sample_rate": 44100,
                "hop_size": 512,
                "binary_data_dir": "checkpoints/variance/binary",
                "datasets": [],
                "dictionaries": {"other": "dictionaries/custom_dict.txt"},
                "extra_phonemes": ["AP", "SP", "pau"],
                "merged_phoneme_groups": [],
                "num_spk": 1,
                "use_spk_id": False,
                "num_lang": 1,
                "use_lang_id": False,
                "diff_loss_type": "l1",
                "main_loss_type": "l1",
                "diff_accelerator": "unipc",
                "hnsep": "world",
                "predict_dur": True,
                "predict_pitch": False,
                "predict_energy": False,
                "predict_breathiness": False,
                "predict_tension": False,
                "predict_voicing": False,
                "use_melody_encoder": False,
                "use_note_rest": True,
                "use_continuous_acceleration": True,
                "binarization_args": {"prefer_ds": False},
                "variances_prediction_args": {
                    "backbone_type": "wavenet",
                    "backbone_args": {
                        "num_channels": 192,
                        "num_layers": 10,
                        "dilation_cycle_length": 4,
                        "dropout_rate": 0.0,
                        "strong_cond": True,
                    },
                },
                "pitch_prediction_args": {
                    "backbone_type": "wavenet",
                    "backbone_args": {
                        "num_channels": 256,
                        "num_layers": 20,
                        "dilation_cycle_length": 5,
                        "dropout_rate": 0.0,
                        "strong_cond": True,
                    },
                },
                "tension_logit_max": 8,
                "tension_logit_min": -8,
                "tension_smooth_width": 0.06,
                "voicing_smooth_width": 0.06,
                "breathiness_smooth_width": 0.06,
                "energy_smooth_width": 0.06,
                "max_batch_size": 24,
                "val_check_interval": 2000,
                "max_updates": 100000,
                "num_sanity_val_steps": 1,
                "pl_trainer_accelerator": "auto",
                "pl_trainer_devices": "auto",
                "pl_trainer_precision": "16-mixed",
                "ds_workers": max(2, min(8, (os.cpu_count() or 4) // 2)),
            }
            with open(self.variance_config_file, "w", encoding="utf-8") as f:
                yaml.dump(default_var, f, default_flow_style=False, sort_keys=False)
            created_files.append("DiffSinger/configs/variance.yaml")

        if not os.path.exists(self.lang_sample_json):
            with open(self.lang_sample_json, "w", encoding="utf-8") as f:
                json.dump({"vowels": ["a", "i", "u", "e", "o"], "liquids": {"y": True, "w": True, "l": True, "r": True}}, f, indent=4)
            created_files.append("nnsvs-db-converter/lang.sample.json")

        return {
            "status": "ok",
            "base_path": self.base_path,
            "created_dirs": created_dirs,
            "created_files": created_files,
            "summary_th": (
                f"ตรวจสอบโครงสร้างโฟลเดอร์ Local DiffSinger AI เสร็จสมบูรณ์! "
                f"(สร้างโฟลเดอร์ใหม่ {len(created_dirs)} รายการ, สร้างไฟล์ตั้งต้น {len(created_files)} รายการ)"
            ),
        }

    def create_sample_workspace(self) -> str:
        """สร้างโฟลเดอร์ตัวอย่าง raw_data/sample_thai_singer/speaker_01 พร้อมไฟล์คำแนะนำเพื่อฝึกใช้งาน"""
        self.ensure_all_directories()
        sample_spk_dir = os.path.join(self.raw_data_dir, "sample_thai_singer", "speaker_01")
        os.makedirs(sample_spk_dir, exist_ok=True)
        readme_path = os.path.join(sample_spk_dir, "README_วิธีวางไฟล์เสียงและป้ายกำกับ.txt")
        content = (
            "=== คู่มือการวางไฟล์ข้อมูลดิบ (Raw Data) สำหรับ DELTA SYNTH DiffSinger ===\n\n"
            "1. นำไฟล์เสียงร้อง (.wav) แบบ Mono 44.1kHz (ไม่มีดนตรีประกอบ/ไม่มีเสียงสะท้อน) มาวางในโฟลเดอร์นี้\n"
            "2. นำไฟล์ป้ายกำกับคำอ่าน (.lab) ที่ตั้งชื่อตรงกับไฟล์ .wav (เช่น song01.wav คู่กับ song01.lab) มาวางคู่กัน\n"
            "3. ตัวอย่างรูปแบบข้อมูลภายในไฟล์ .lab (หน่วยเวลาเป็น 100 nanoseconds ของ HTK):\n"
            "   0 2500000 SP\n"
            "   2500000 4100000 k\n"
            "   4100000 7800000 a\n"
            "   7800000 10500000 SP\n\n"
            "4. เมื่อวางไฟล์ครบแล้ว ให้ไปที่แท็บ [2. การเตรียมข้อมูล] แล้วเลือกโฟลเดอร์:\n"
            f"   {os.path.join(self.raw_data_dir, 'sample_thai_singer')}\n"
        )
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(content)
        return os.path.join(self.raw_data_dir, "sample_thai_singer")

    def inspect_raw_data_folder(self, folder_path: str) -> dict:
        """ตรวจสอบความถูกต้องของโฟลเดอร์ข้อมูลดิบ (.wav และ .lab หรือ transcriptions.csv)"""
        if not folder_path or not os.path.exists(folder_path):
            return {
                "valid": False,
                "wav_count": 0,
                "lab_count": 0,
                "csv_count": 0,
                "speakers": [],
                "message_th": "ยังไม่ได้เลือกโฟลเดอร์ หรือโฟลเดอร์ที่เลือกไม่มีอยู่จริงในระบบ",
            }
        wav_count = 0
        lab_count = 0
        csv_count = 0
        speakers = []
        for entry in sorted(os.listdir(folder_path)):
            if entry.startswith("."):
                continue
            sub = os.path.join(folder_path, entry)
            if os.path.isdir(sub):
                speakers.append(entry)
        for root, dirs, files in os.walk(folder_path):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if f.lower().endswith(".wav"):
                    wav_count += 1
                elif f.lower().endswith(".lab"):
                    lab_count += 1
                elif f.lower() == "transcriptions.csv":
                    csv_count += 1

        if wav_count == 0 and csv_count == 0:
            return {
                "valid": False,
                "wav_count": wav_count,
                "lab_count": lab_count,
                "csv_count": csv_count,
                "speakers": speakers,
                "message_th": (
                    f"ไม่พบไฟล์เสียง (.wav) หรือไฟล์ transcriptions.csv ในโฟลเดอร์ '{os.path.basename(folder_path)}' "
                    "กรุณาตรวจสอบว่าได้วางไฟล์ .wav คู่กับ .lab ในโฟลเดอร์ย่อยของผู้พูดแล้ว"
                ),
            }
        return {
            "valid": True,
            "wav_count": wav_count,
            "lab_count": lab_count,
            "csv_count": csv_count,
            "speakers": speakers,
            "message_th": (
                f"ตรวจพบผู้พูด {len(speakers)} รายการ | ไฟล์เสียง .wav: {wav_count} ไฟล์ | "
                f"ไฟล์ป้ายกำกับ .lab: {lab_count} ไฟล์ | ไฟล์ CSV: {csv_count} ไฟล์ (พร้อมประมวลผล)"
            ),
        }


class HardwareAccelerator:
    """
    ระบบตรวจจับและบริหารจัดการฮาร์ดแวร์แบบไร้ขีดจำกัด (Universal Hardware Compute Engine)
    รองรับ:
      - NVIDIA CUDA (ทุกเวอร์ชัน พร้อมตรวจจับผ่าน nvidia-smi, torch.cuda และ nvcc)
      - AMD ROCm / HIP (Radeon RX / Instinct บน Linux และ Windows HIP)
      - DirectML (torch-directml และ onnxruntime-directml สำหรับการ์ดจอ AMD, Intel Arc, NVIDIA, Qualcomm ทุกชนิดบน Windows)
      - Apple Silicon MPS (Metal Performance Shaders สำหรับ Mac M1/M2/M3/M4)
      - Intel XPU (Intel Arc / Data Center GPU)
      - CPU + GPU Cooperative Hybrid Pipeline (ให้ CPU และการ์ดจอช่วยกันประมวลผลตั้งแต่ต้นจนจบ)
    """

    MODES = [
        ("auto_hybrid", "อัตโนมัติ: CPU + การ์ดจอทำงานร่วมกัน (Hybrid Cooperative แนะนำ)"),
        ("cuda", "NVIDIA CUDA (การ์ดจอ NVIDIA + CPU ช่วยเตรียมข้อมูล)"),
        ("directml", "DirectML (การ์ดจอ AMD Radeon / Intel Arc / DX12 ทุกค่าย + CPU)"),
        ("rocm", "AMD ROCm / HIP (การ์ดจอ AMD Radeon / Instinct + CPU)"),
        ("mps", "Apple Silicon MPS (ชิป Apple M-Series + CPU)"),
        ("cpu_boost", "CPU Multi-Core Boost (ใช้ CPU ทุกคอร์เต็มประสิทธิภาพ ไม่ง้อการ์ดจอ)"),
    ]

    def __init__(self):
        self.cpu_count = os.cpu_count() or 4
        self.optimal_workers = max(2, min(8, self.cpu_count - 1 if self.cpu_count > 2 else 2))
        self.last_probe = None

    def detect_all_hardware(self) -> dict:
        """ตรวจจับฮาร์ดแวร์ทั้งหมดในเครื่อง ทั้ง CPU, RAM, NVIDIA CUDA, AMD ROCm, DirectML, Apple MPS"""
        info = {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_name": platform.processor() or "Multi-Core Processor",
            "cpu_cores": self.cpu_count,
            "optimal_workers": self.optimal_workers,
            "ram_gb": self._detect_ram_gb(),
            "cuda_available": False,
            "cuda_version": None,
            "cuda_devices": [],
            "rocm_available": False,
            "rocm_version": None,
            "rocm_devices": [],
            "directml_available": False,
            "directml_devices": [],
            "mps_available": False,
            "xpu_available": False,
            "gpu_vendor": "CPU / Integrated",
            "recommended_mode": "auto_hybrid",
            "active_backend": "cpu_hybrid",
            "recommended_batch_acoustic": 6,
            "recommended_batch_variance": 16,
            "vram_gb": 0.0,
        }

        # 1. Probe PyTorch capabilities if installed in current python
        try:
            import torch
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                info["cuda_available"] = True
                info["cuda_version"] = getattr(torch.version, "cuda", None) or "Detected"
                for i in range(torch.cuda.device_count()):
                    dev_name = torch.cuda.get_device_name(i)
                    info["cuda_devices"].append(dev_name)
                    try:
                        props = torch.cuda.get_device_properties(i)
                        vram = round(props.total_memory / (1024 ** 3), 1)
                        if vram > info["vram_gb"]:
                            info["vram_gb"] = vram
                    except Exception:
                        pass
                if getattr(torch.version, "hip", None):
                    info["rocm_available"] = True
                    info["rocm_version"] = torch.version.hip
                    info["rocm_devices"] = list(info["cuda_devices"])
                    info["gpu_vendor"] = "AMD ROCm"
                else:
                    info["gpu_vendor"] = "NVIDIA CUDA"

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                info["mps_available"] = True
                info["gpu_vendor"] = "Apple Silicon MPS"

            if hasattr(torch, "xpu") and torch.xpu.is_available():
                info["xpu_available"] = True
                info["gpu_vendor"] = "Intel XPU"
        except Exception:
            pass

        # 2. Probe DirectML (torch_directml / onnxruntime-directml)
        try:
            import torch_directml
            dml_count = torch_directml.device_count()
            if dml_count > 0:
                info["directml_available"] = True
                for i in range(dml_count):
                    info["directml_devices"].append(torch_directml.device_name(i))
                if info["gpu_vendor"] == "CPU / Integrated":
                    info["gpu_vendor"] = "DirectML GPU (AMD/Intel/NVIDIA)"
        except Exception:
            pass

        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            if "DmlExecutionProvider" in providers and not info["directml_available"]:
                info["directml_available"] = True
                info["directml_devices"].append("ONNX DirectML Execution Provider")
            if "ROCMExecutionProvider" in providers and not info["rocm_available"]:
                info["rocm_available"] = True
                info["rocm_devices"].append("ONNX ROCm Execution Provider")
        except Exception:
            pass

        # 3. CLI / OS-level GPU detection (works even before Conda env A is activated!)
        if not info["cuda_available"]:
            try:
                smi_out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    stderr=subprocess.STDOUT,
                    timeout=3,
                ).decode("utf-8", errors="ignore").strip()
                if smi_out:
                    info["cuda_available"] = True
                    for line in smi_out.splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if parts:
                            info["cuda_devices"].append(parts[0])
                        if len(parts) > 1 and "MiB" in parts[1]:
                            try:
                                mib = float(parts[1].replace("MiB", "").strip())
                                info["vram_gb"] = max(info["vram_gb"], round(mib / 1024.0, 1))
                            except Exception:
                                pass
                    info["gpu_vendor"] = "NVIDIA CUDA"
            except Exception:
                pass

        if not info["cuda_version"]:
            try:
                nvcc_out = subprocess.check_output(["nvcc", "--version"], stderr=subprocess.STDOUT, timeout=3).decode("utf-8", errors="ignore")
                for line in nvcc_out.splitlines():
                    if "release" in line.lower():
                        release_part = line.split(",")[-2]
                        info["cuda_version"] = release_part.split()[1]
                        info["cuda_available"] = True
                        break
            except Exception:
                pass

        # Check AMD ROCm / Radeon GPU on Linux & Windows
        if not info["rocm_available"]:
            try:
                rocm_out = subprocess.check_output(["rocm-smi", "--showproductname"], stderr=subprocess.STDOUT, timeout=3).decode("utf-8", errors="ignore")
                if "GPU" in rocm_out or "Card" in rocm_out:
                    info["rocm_available"] = True
                    info["rocm_devices"].append("AMD ROCm GPU")
                    info["gpu_vendor"] = "AMD ROCm"
            except Exception:
                pass

        if is_windows() and not info["cuda_available"] and not info["directml_available"]:
            # Check Windows video controllers via PowerShell/WMIC for AMD Radeon / Intel Arc
            try:
                ps_cmd = ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]
                gpu_names = subprocess.check_output(ps_cmd, stderr=subprocess.STDOUT, timeout=4).decode("utf-8", errors="ignore").splitlines()
                for gname in gpu_names:
                    gname_clean = gname.strip()
                    if not gname_clean:
                        continue
                    low = gname_clean.lower()
                    if any(k in low for k in ["radeon", "amd", "rx ", "vega", "firepro"]):
                        info["directml_available"] = True
                        info["directml_devices"].append(f"{gname_clean} (DirectML / ROCm)")
                        info["gpu_vendor"] = f"AMD ({gname_clean})"
                    elif any(k in low for k in ["arc", "iris", "intel", "uhd"]):
                        info["directml_available"] = True
                        info["directml_devices"].append(f"{gname_clean} (DirectML)")
                        if "AMD" not in info["gpu_vendor"]:
                            info["gpu_vendor"] = f"Intel ({gname_clean})"
                    elif any(k in low for k in ["nvidia", "geforce", "rtx", "gtx", "quadro"]):
                        info["cuda_available"] = True
                        info["cuda_devices"].append(gname_clean)
                        info["gpu_vendor"] = f"NVIDIA ({gname_clean})"
            except Exception:
                pass

        # Determine active backend & recommended batch sizes
        if info["rocm_available"]:
            info["active_backend"] = "rocm_hybrid"
        elif info["cuda_available"]:
            info["active_backend"] = "cuda_hybrid"
        elif info["directml_available"]:
            info["active_backend"] = "directml_hybrid"
        elif info["mps_available"]:
            info["active_backend"] = "mps_hybrid"
        elif info["xpu_available"]:
            info["active_backend"] = "xpu_hybrid"
        else:
            info["active_backend"] = "cpu_hybrid"

        vram = info["vram_gb"]
        if vram >= 12:
            info["recommended_batch_acoustic"] = 12
            info["recommended_batch_variance"] = 32
        elif vram >= 8:
            info["recommended_batch_acoustic"] = 9
            info["recommended_batch_variance"] = 24
        elif vram >= 4 or info["directml_available"] or info["mps_available"]:
            info["recommended_batch_acoustic"] = 6
            info["recommended_batch_variance"] = 16
        else:
            info["recommended_batch_acoustic"] = 4
            info["recommended_batch_variance"] = 12

        self.last_probe = info
        return info

    def _detect_ram_gb(self) -> float:
        try:
            import psutil
            return round(psutil.virtual_memory().total / (1024 ** 3), 1)
        except Exception:
            try:
                if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                    return round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 1)
            except Exception:
                pass
            return 16.0

    def build_execution_env(self, selected_mode: str = "auto_hybrid") -> dict:
        """
        สร้าง Environment Variables สำหรับให้ทั้ง CPU และการ์ดจอ (CUDA / DirectML / ROCm / MPS)
        ทำงานประสานกันอย่างเต็มประสิทธิภาพตั้งแต่ขั้นตอนแรกจนจบกระบวนการ
        """
        hw = self.last_probe or self.detect_all_hardware()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = "."

        # CPU Cooperative Multi-Threading Optimization
        threads_str = str(self.optimal_workers)
        env["OMP_NUM_THREADS"] = threads_str
        env["MKL_NUM_THREADS"] = threads_str
        env["OPENBLAS_NUM_THREADS"] = threads_str
        env["NUMEXPR_MAX_THREADS"] = str(self.cpu_count)
        env["TORCH_NUM_THREADS"] = threads_str
        env["DELTA_SYNTH_CPU_WORKERS"] = threads_str
        env["DELTA_SYNTH_HYBRID_COOPERATIVE"] = "1"

        mode = (selected_mode or "auto_hybrid").lower()

        if mode == "cpu_boost":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env["HIP_VISIBLE_DEVICES"] = "-1"
            env["DELTA_SYNTH_BACKEND"] = "cpu"
        elif mode == "directml" or (mode == "auto_hybrid" and hw["directml_available"] and not hw["cuda_available"] and not hw["rocm_available"]):
            env["DELTA_SYNTH_BACKEND"] = "directml"
            env["ORT_DIRECTML_DEVICE_ID"] = "0"
            # Allow CPU fallback cleanly when an operator is unsupported in DirectML
            env["PYTORCH_JIT"] = "0"
        elif mode == "rocm" or (mode == "auto_hybrid" and hw["rocm_available"]):
            env["DELTA_SYNTH_BACKEND"] = "rocm"
            env["HIP_VISIBLE_DEVICES"] = env.get("HIP_VISIBLE_DEVICES", "0")
            env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
            # Enable consumer AMD Radeon RX 6000/7000 compatibility if not already set
            if "HSA_OVERRIDE_GFX_VERSION" not in env:
                env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
            env["MIOPEN_FIND_MODE"] = "FAST"
        elif mode == "mps" or (mode == "auto_hybrid" and hw["mps_available"]):
            env["DELTA_SYNTH_BACKEND"] = "mps"
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        elif mode == "cuda" or (mode == "auto_hybrid" and hw["cuda_available"]):
            env["DELTA_SYNTH_BACKEND"] = "cuda"
            env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        else:
            # Universal fallback: Hybrid CPU + opportunistic GPU
            env["DELTA_SYNTH_BACKEND"] = "hybrid_cpu_gpu"
            if hw["cuda_available"] or hw["rocm_available"]:
                env["CUDA_VISIBLE_DEVICES"] = "0"
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""

        return env

    def format_hardware_summary_th(self, selected_mode: str = "auto_hybrid") -> str:
        """สรุปสถานะฮาร์ดแวร์และการทำงานร่วมกันของ CPU + GPU เป็นภาษาไทย"""
        hw = self.last_probe or self.detect_all_hardware()
        gpu_list = hw["cuda_devices"] or hw["rocm_devices"] or hw["directml_devices"]
        if hw["mps_available"] and not gpu_list:
            gpu_list = ["Apple Silicon Unified GPU (MPS)"]
        gpu_text = ", ".join(gpu_list) if gpu_list else "ไม่พบการ์ดจอแยก (ใช้ระบบประสานงาน CPU Multi-Core + DirectML/Hybrid)"
        vram_text = f" (VRAM ~{hw['vram_gb']} GB)" if hw["vram_gb"] > 0 else ""

        return (
            f"โหมดประมวลผล: [{selected_mode.upper()}] | "
            f"การ์ดจอ (GPU): {gpu_text}{vram_text} | "
            f"ซีพียู (CPU): {hw['cpu_cores']} คอร์ (จัดสรร {hw['optimal_workers']} เธรดช่วยการ์ดจอโหลดข้อมูลขนาน) | "
            f"RAM: {hw['ram_gb']} GB | "
            f"ค่าแนะนำ Batch Size -> Acoustic: {hw['recommended_batch_acoustic']}, Variance: {hw['recommended_batch_variance']}"
        )

    def patch_diffsinger_for_universal_hardware(self, diffsinger_dir: str) -> list:
        """
        แพตช์สคริปต์ของ DiffSinger ให้รองรับการทำงานร่วมกันระหว่าง CPU และการ์ดจอทุกค่าย:
        - รองรับ DirectML (torch_directml) สำหรับการ์ดจอ AMD / Intel Arc บน Windows
        - รองรับ AMD ROCm / HIP
        - รองรับ Apple MPS
        - รองรับ Tensor Cores บน NVIDIA RTX
        - รองรับ CPU Multi-Core DataLoader + Pin Memory
        """
        patched_files = []
        if not os.path.exists(diffsinger_dir):
            return patched_files

        # 1. Create universal hardware bridge inside DiffSinger/utils/delta_hw_bridge.py
        utils_dir = os.path.join(diffsinger_dir, "utils")
        os.makedirs(utils_dir, exist_ok=True)
        bridge_file = os.path.join(utils_dir, "delta_hw_bridge.py")

        bridge_code = r"""# -*- coding: utf-8 -*-
# Auto-generated by DELTA SYNTH v3.0.0 — Universal Hardware Bridge (CUDA / DirectML / ROCm / MPS / CPU-GPU Hybrid)
import os
import torch

def configure_universal_hardware():
    backend = os.environ.get("DELTA_SYNTH_BACKEND", "hybrid_cpu_gpu")
    workers = int(os.environ.get("DELTA_SYNTH_CPU_WORKERS", max(2, (os.cpu_count() or 4) // 2)))
    try:
        torch.set_num_threads(workers)
    except Exception:
        pass

    # Enable Tensor Cores automatically on NVIDIA / ROCm
    if hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("medium")
        except Exception:
            pass

    if torch.cuda.is_available():
        try:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass
        return "cuda", torch.device("cuda")

    # DirectML Support (AMD Radeon / Intel Arc / DX12 on Windows)
    if backend in ("directml", "hybrid_cpu_gpu", "auto_hybrid"):
        try:
            import torch_directml
            if torch_directml.is_available():
                dml_dev = torch_directml.device()
                # Monkey-patch torch.Tensor.cuda to transparently route to DirectML when CUDA is absent
                if not torch.cuda.is_available():
                    _orig_to = torch.Tensor.to
                    torch.Tensor.cuda = lambda self, *args, **kwargs: _orig_to(self, dml_dev)
                return "directml", dml_dev
        except Exception:
            pass

    # Apple Silicon MPS Support
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return "mps", torch.device("mps")

    return "cpu", torch.device("cpu")

ACTIVE_BACKEND, ACTIVE_DEVICE = configure_universal_hardware()
"""
        with open(bridge_file, "w", encoding="utf-8") as f:
            f.write(bridge_code)
        patched_files.append("DiffSinger/utils/delta_hw_bridge.py")

        # 2. Patch training/acoustic_task.py and training/variance_task.py if present
        for rel_task in ["training/acoustic_task.py", "training/variance_task.py"]:
            task_path = os.path.join(diffsinger_dir, rel_task)
            if os.path.exists(task_path):
                with open(task_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                injection = (
                    "import utils.delta_hw_bridge as _delta_hw\n"
                    "if hasattr(torch, 'set_float32_matmul_precision'):\n"
                    "    torch.set_float32_matmul_precision('medium')\n"
                )
                if "delta_hw_bridge" not in content:
                    if "matplotlib.use('Agg')" in content:
                        content = content.replace(
                            "matplotlib.use('Agg')",
                            "matplotlib.use('Agg')\n" + injection,
                            1,
                        )
                    else:
                        content = injection + content
                    with open(task_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    patched_files.append(f"DiffSinger/{rel_task}")

        # 3. Patch scripts/train.py, scripts/binarize.py, scripts/infer.py if present
        for rel_script in ["scripts/train.py", "scripts/binarize.py", "scripts/infer.py", "scripts/export.py"]:
            sp = os.path.join(diffsinger_dir, rel_script)
            if os.path.exists(sp):
                with open(sp, "r", encoding="utf-8", errors="ignore") as f:
                    sc = f.read()
                if "delta_hw_bridge" not in sc:
                    sc = "import utils.delta_hw_bridge\n" + sc
                    with open(sp, "w", encoding="utf-8") as f:
                        f.write(sc)
                    patched_files.append(f"DiffSinger/{rel_script}")

        return patched_files


class ThaiErrorDiagnostics:
    """
    ระบบวิเคราะห์ข้อผิดพลาด ระบุสาเหตุ และแนะนำวิธีแก้ไขปัญหาแบบครบวงจร (Thai Error Diagnostic Engine)
    ตรวจจับทั้งข้อผิดพลาดจาก Python, PyTorch, CUDA/DirectML/ROCm, ข้อมูลเสียง, พจนานุกรม และ ONNX
    """

    ERROR_PATTERNS = [
        {
            "pattern": r"(CUDA out of memory|OutOfMemoryError|DefaultCPUAllocator: not enough memory|AllocateTensor.*failed|DML.*out of memory)",
            "title": "หน่วยความจำการ์ดจอหรือแรมไม่เพียงพอ (Out of Memory - OOM)",
            "cause": (
                "ขนาด Batch Size (จำนวนไฟล์ที่ประมวลผลพร้อมกัน) หรือความยาวเซกเมนต์เสียงสูงเกินกว่าที่หน่วยความจำของการ์ดจอ (VRAM) "
                "หรือ RAM ของระบบจะรองรับได้ในรอบเดียว"
            ),
            "solution": (
                "1. ไปที่แท็บ [3. การตั้งค่า] แล้วลดค่า 'ขนาดแบทช์สูงสุด (Max Batch Size)' ลง (เช่น ลดเป็น 4 หรือ 2 สำหรับ Acoustic และ 8 สำหรับ Variance)\n"
                "2. กดปุ่ม 'บันทึกการตั้งค่า (Save Configuration)' อีกครั้ง (ไม่ต้อง Binarize ใหม่)\n"
                "3. หากใช้โหมดประมวลผลล่วงหน้าแบบ VR ให้ลองปิดตัวเลือก VR หรือสลับโหมดฮาร์ดแวร์เป็น 'CPU + การ์ดจอทำงานร่วมกัน (Hybrid)'"
            ),
            "auto_fix_type": "reduce_batch_size",
        },
        {
            "pattern": r"(Sample larger than population|Not enough samples in|มีตัวอย่างไม่เพียงพอใน)",
            "title": "จำนวนไฟล์ตัวอย่างเสียงของผู้พูดมีน้อยเกินไป (น้อยกว่า 3 เซกเมนต์)",
            "cause": (
                "DiffSinger ต้องการสุ่มไฟล์เสียงอย่างน้อย 3 รายการจาก transcriptions.csv เพื่อใช้เป็นชุดทดสอบ (Validation Test Prefixes) "
                "แต่โฟลเดอร์ของผู้พูดมีข้อมูลเสียงที่ตัดแบ่งแล้วน้อยกว่า 3 ไฟล์"
            ),
            "solution": (
                "1. ระบบ DELTA SYNTH v3.0.0 ได้ปรับลอจิกให้อัตโนมัติเพื่อให้สามารถสร้างไฟล์ Config ได้แม้มีเพียง 1-2 ไฟล์\n"
                "2. อย่างไรก็ตาม เพื่อคุณภาพเสียงร้องที่ดี แนะนำให้เพิ่มไฟล์เสียงร้อง (.wav คู่กับ .lab) ให้มีความยาวรวมอย่างน้อย 5-15 นาที "
                "หรือลดค่า 'ความยาวสูงสุดของเซกเมนต์' ในแท็บที่ 2 เพื่อให้ตัดแบ่งได้จำนวนท่อนมากขึ้น"
            ),
            "auto_fix_type": "fix_test_prefixes",
        },
        {
            "pattern": r"(FileNotFoundError.*transcriptions\.csv|No such file or directory.*transcriptions\.csv)",
            "title": "ไม่พบไฟล์ข้อมูล transcriptions.csv ในโฟลเดอร์ชุดข้อมูล",
            "cause": (
                "คุณเลือกโฟลเดอร์ผิดตำแหน่ง หรือยังไม่ได้รันขั้นตอน 'เตรียมข้อมูล (Prepare Data)' ในแท็บที่ 2 "
                "จึงยังไม่มีไฟล์ transcriptions.csv และโฟลเดอร์ wavs/"
            ),
            "solution": (
                "1. หากเพิ่งมีแค่ไฟล์ .wav กับ .lab ให้ไปทำขั้นตอนในแท็บ [2. การเตรียมข้อมูล] ก่อน\n"
                "2. ในแท็บ [3. การตั้งค่า] ปุ่ม 'เลือกโฟลเดอร์ข้อมูลที่จัดรูปแบบแล้ว' ต้องเลือกโฟลเดอร์แม่ที่มีโฟลเดอร์ย่อยของผู้พูด "
                "(ซึ่งข้างในโฟลเดอร์ผู้พูดแต่ละคนมีไฟล์ transcriptions.csv อยู่)"
            ),
            "auto_fix_type": "ensure_dirs",
        },
        {
            "pattern": r"(FileNotFoundError.*langloader\.yaml|FileNotFoundError.*merged\.yaml)",
            "title": "ไม่พบไฟล์ตั้งค่าภาษา langloader.yaml หรือ merged.yaml",
            "cause": "โฟลเดอร์ DiffSinger/dictionaries ยังไม่มีไฟล์ตั้งค่าพจนานุกรมเริ่มต้น หรือยังไม่ได้กดอัปเดตเครื่องมือ",
            "solution": (
                "1. กดปุ่ม 'ตรวจสอบและซ่อมแซมโฟลเดอร์อัตโนมัติ (Auto-Repair Paths)' บนแถบด้านบนของโปรแกรม\n"
                "2. ระบบจะสร้างไฟล์ langloader.yaml และ merged.yaml เริ่มต้นให้อัตโนมัติทันที"
            ),
            "auto_fix_type": "ensure_dirs",
        },
        {
            "pattern": r"(FileNotFoundError.*spk_map\.json|No such file or directory.*spk_map\.json)",
            "title": "ไม่พบไฟล์ spk_map.json ในโฟลเดอร์ Checkpoint ที่เลือก",
            "cause": (
                "โฟลเดอร์ Checkpoint ที่เลือกยังไม่ได้ผ่านการประมวลผลข้อมูลเบื้องต้น (Binarize) หรือการฝึกสอน (Train) "
                "หรือคุณเผลอเลือกโฟลเดอร์ย่อย /onnx แทนที่จะเลือกโฟลเดอร์แม่ของ Checkpoint"
            ),
            "solution": (
                "1. ตรวจสอบว่าได้รันขั้นตอน '3a. ประมวลผลข้อมูลเบื้องต้น (Binarize)' และ '3b. ฝึกฝน (Train)' จนมีไฟล์ model_ckpt_steps_*.ckpt แล้ว\n"
                "2. ตอนส่งออก ONNX ให้เลือกโฟลเดอร์ Checkpoint หลัก (เช่น DiffSinger/checkpoints/my_aco) ห้ามเลือกโฟลเดอร์ย่อย onnx"
            ),
            "auto_fix_type": "create_default_spk_map",
        },
        {
            "pattern": r"(nvcc.*not found|CUDA is not available|Torch not compiled with CUDA enabled|No CUDA GPUs are available)",
            "title": "ไม่พบ NVIDIA CUDA หรือเครื่องนี้ใช้การ์ดจอค่ายอื่น (AMD / Intel / CPU)",
            "cause": (
                "โปรแกรมตรวจไม่พบชุดคำสั่ง NVIDIA CUDA Toolkit (อาจใช้การ์ดจอ AMD Radeon, Intel Arc, หรือไม่ได้ลงไดรเวอร์ CUDA)"
            ),
            "solution": (
                "1. ใน DELTA SYNTH v3.0.0 คุณสามารถเทรนได้ทันทีโดยไม่ง้อ CUDA!\n"
                "2. เปลี่ยนโหมดฮาร์ดแวร์ที่แถบด้านบนเป็น 'อัตโนมัติ: CPU + การ์ดจอทำงานร่วมกัน (Hybrid)' หรือ 'DirectML' (สำหรับ AMD/Intel บน Windows) หรือ 'AMD ROCm'\n"
                "3. หากต้องการติดตั้งไลบรารี DirectML/ROCm ลงในสภาพแวดล้อม Conda ให้กดปุ่ม 'ตั้งค่าสภาพแวดล้อมฮาร์ดแวร์ใหม่' ในแท็บที่ 1"
            ),
            "auto_fix_type": "switch_to_hybrid_hardware",
        },
        {
            "pattern": r"(KeyError:.*phoneme|Phoneme.*not found in dictionary|AssertionError.*ph_seq)",
            "title": "พบหน่วยเสียง (Phoneme) ในป้ายกำกับที่ไม่มีอยู่ในพจนานุกรม (Dictionary Mismatch)",
            "cause": (
                "ในไฟล์ .lab หรือ transcriptions.csv มีสัญลักษณ์หน่วยเสียง (Phoneme) ที่ไม่ได้ถูกระบุไว้ในไฟล์พจนานุกรม (custom_dict.txt) "
                "หรือไม่ได้อยู่ในรายการหน่วยเสียงเพิ่มเติม (Extra Phonemes)"
            ),
            "solution": (
                "1. ไปที่แท็บ [3. การตั้งค่า] แล้วกดปุ่ม 'แก้ไขการตั้งค่าภาษา (Langloader)'\n"
                "2. เพิ่มหน่วยเสียงที่ขาดหายไปในช่อง 'หน่วยเสียงเพิ่มเติม (Extra phonemes)' คั่นด้วยเครื่องหมายจุลภาค (,)\n"
                "3. หรือรันขั้นตอน 'เตรียมข้อมูล' ในแท็บที่ 2 ใหม่เพื่อให้ระบบสแกนไฟล์ .lab แล้วสร้าง custom_dict.txt ให้อัตโนมัติ"
            ),
            "auto_fix_type": "ensure_dirs",
        },
        {
            "pattern": r"(conda.*not recognized|conda\.bat.*not found|difftrainerA.*not found|EnvironmentLocationNotFound)",
            "title": "ไม่พบสภาพแวดล้อม Conda (difftrainerA / difftrainerB)",
            "cause": "ยังไม่ได้ติดตั้ง Miniconda หรือยังไม่ได้สร้างสภาพแวดล้อมแยกสำหรับ DiffSinger (difftrainerA) และ ONNX (difftrainerB)",
            "solution": (
                "1. ระบบ DELTA SYNTH จะสลับไปใช้ Python ปัจจุบันของระบบให้อัตโนมัติหากไม่พบ Conda\n"
                "2. หากต้องการสร้างสภาพแวดล้อม Conda แบบครบชุด ให้รันไฟล์ 'conda_installer.bat' หรือกดปุ่ม 'ติดตั้ง/ซ่อมแซมสภาพแวดล้อม Conda' ในแท็บที่ 1"
            ),
            "auto_fix_type": "none",
        },
        {
            "pattern": r"(ConnectionError|URLError|ReadTimeout|MaxRetryError|Failed to establish a new connection)",
            "title": "ไม่สามารถเชื่อมต่ออินเทอร์เน็ตเพื่อดาวน์โหลดเครื่องมือจาก GitHub ได้",
            "cause": "การเชื่อมต่ออินเทอร์เน็ตขัดข้อง หรือถูกบล็อกโดยไฟร์วอลล์/VPN ขณะดาวน์โหลดไฟล์โมเดลพื้นฐาน",
            "solution": (
                "1. ตรวจสอบการเชื่อมต่ออินเทอร์เน็ตของเครื่องคอมพิวเตอร์\n"
                "2. หากมีไฟล์ DiffSinger, SOME, และ nnsvs-db-converter อยู่ในโฟลเดอร์เครื่องแล้ว สามารถใช้งานแบบ Offline ได้ทันทีโดยไม่ต้องกดดาวน์โหลดซ้ำ"
            ),
            "auto_fix_type": "none",
        },
        {
            "pattern": r"(TclError|expected integer but got|expected floating-point number but got)",
            "title": "ข้อมูลตัวเลขในช่องกรอกไม่ถูกต้อง หรือเป็นค่าว่างชั่วคราว",
            "cause": "มีการลบตัวเลขในช่องกรอกจนว่างเปล่า หรือพิมพ์ตัวอักษรปนในช่องที่ต้องการเฉพาะตัวเลข",
            "solution": (
                "1. กรอกเฉพาะตัวเลขจำนวนเต็มหรือทศนิยมตามที่แต่ละช่องกำหนด (เช่น ความถี่ในการบันทึก = 2000, ขนาดแบทช์ = 9)\n"
                "2. สามารถกดปุ่ม 'เติมค่าแนะนำอัตโนมัติ' เพื่อให้โปรแกรมกรอกตัวเลขที่เหมาะสมให้ทันที"
            ),
            "auto_fix_type": "reset_numeric_defaults",
        },
    ]

    @classmethod
    def analyze_error(cls, error_text: str, stage_name: str = "การทำงานของระบบ") -> dict:
        """วิเคราะห์ข้อความแจ้งเตือนหรือข้อผิดพลาด แล้วคืนค่าสาเหตุและวิธีแก้ไขเป็นภาษาไทยอย่างละเอียด"""
        raw = str(error_text or "").strip()
        for item in cls.ERROR_PATTERNS:
            if re.search(item["pattern"], raw, re.IGNORECASE):
                return {
                    "stage": stage_name,
                    "title": item["title"],
                    "cause": item["cause"],
                    "solution": item["solution"],
                    "auto_fix_type": item["auto_fix_type"],
                    "raw_error": raw[-800:] if len(raw) > 800 else raw,
                }

        # Generic intelligent fallback in Thai
        return {
            "stage": stage_name,
            "title": f"พบข้อผิดพลาดระหว่างขั้นตอน: {stage_name}",
            "cause": (
                "เกิดข้อผิดพลาดจากคำสั่งประมวลผลย่อย หรือพาธของไฟล์ข้อมูล/การตั้งค่าไม่ตรงกับโครงสร้างที่ DiffSinger กำหนด "
                f"(รายละเอียดเทคนิค: {raw[:250] if raw else 'ไม่ระบุ'})"
            ),
            "solution": (
                "1. กดปุ่ม 'ตรวจสอบและซ่อมแซมโฟลเดอร์อัตโนมัติ (Auto-Repair Paths)' ที่แถบด้านบนของโปรแกรม\n"
                "2. ตรวจสอบว่าได้เลือกโฟลเดอร์ข้อมูล (Data Folder), โฟลเดอร์บันทึก (Checkpoint Folder), และไฟล์การตั้งค่า (.yaml) ครบถ้วนถูกต้อง\n"
                "3. ดูรายละเอียดบรรทัดสุดท้ายใน 'หน้าต่างบันทึกสถานะการทำงานสด (Live Process Console)' ด้านล่างเพื่อตรวจสอบชื่อไฟล์ที่ระบบแจ้งเตือน"
            ),
            "auto_fix_type": "ensure_dirs",
            "raw_error": raw[-800:] if len(raw) > 800 else raw,
        }


class ThaiTutorialGuide:
    """
    คลังความรู้ภาษาไทย คู่มือการสอนใช้งานทีละขั้นตอน และตัวอย่างการกรอกข้อมูลอย่างละเอียด
    สำหรับผู้ใช้งานทุกระดับ (ตั้งแต่เริ่มต้นจนถึงระดับสตูดิโอ)
    """

    STEP_BY_STEP_GUIDE = [
        {
            "step": "ขั้นตอนที่ 1: การตรวจสอบระบบ ฮาร์ดแวร์ และเตรียมเครื่องมือ (แท็บที่ 1)",
            "summary": "ตั้งค่าการประสานงาน CPU + การ์ดจอ (NVIDIA / AMD DirectML / ROCm / Intel) และตรวจสอบโฟลเดอร์",
            "details": (
                "• เลือกโหมดฮาร์ดแวร์ที่แถบด้านบน: แนะนำให้เลือก 'อัตโนมัติ: CPU + การ์ดจอทำงานร่วมกัน (Hybrid Cooperative)'\n"
                "  ซึ่งจะให้ CPU ทุกคอร์ช่วยแบ่งเบาภาระการอ่านไฟล์เสียง แปลงความถี่ และจัดเตรียม Batch ล่วงหน้าใน RAM\n"
                "  ขณะเดียวกันก็ส่งงานคำนวณโครงข่ายประสาทเทียม (Neural Network) ไปยังการ์ดจอของคุณ (รองรับทั้ง CUDA, DirectML, ROCm, MPS)\n"
                "• กดปุ่ม 'ตรวจสอบและซ่อมแซมโฟลเดอร์อัตโนมัติ' เพื่อให้ระบบสร้างโฟลเดอร์ raw_data, DiffSinger, configs, checkpoints และพจนานุกรมให้ครบถ้วน\n"
                "• หากเพิ่งใช้งานครั้งแรกและต้องการดาวน์โหลดแกนหลัก DiffSinger + SOME + Vocoder จากอินเทอร์เน็ต ให้กดปุ่ม 'อัปเดตเครื่องมือ (Update Tools)'"
            ),
        },
        {
            "step": "ขั้นตอนที่ 2: การเตรียมข้อมูลดิบ และการตัดแบ่งเสียง (แท็บที่ 2)",
            "summary": "แปลงไฟล์เสียงร้อง (.wav) และป้ายกำกับ (.lab) ให้เป็นรูปแบบฐานข้อมูล DiffSinger พร้อมคำนวณระดับเสียง MIDI",
            "details": (
                "• โครงสร้างโฟลเดอร์ที่ถูกต้อง: สร้างโฟลเดอร์ชื่อโมเดลไว้ใน raw_data/ เช่น raw_data/MyThaiSinger/ และสร้างโฟลเดอร์ย่อยสำหรับผู้พูด\n"
                "  เช่น raw_data/MyThaiSinger/Speaker01/ ซึ่งข้างในมีไฟล์ .wav (Mono 44.1kHz) คู่กับไฟล์ .lab (รูปแบบ HTK ที่ขึ้นต้นและลงท้ายด้วย SP หรือ pau)\n"
                "• ตัวอย่างการกรอกข้อมูลในแท็บที่ 2:\n"
                "  - จำนวนความเงียบสูงสุดต่อเซกเมนต์ (Max silences per segment): กรอก 2 (ค่าแนะนำมาตรฐาน เพื่อให้ตัดท่อนเพลงได้พอดี)\n"
                "  - ความยาวสูงสุดของเซกเมนต์ (Max segment length): กรอก 5.0 ถึง 8.0 วินาที (หากการ์ดจอมี VRAM น้อยหรือใช้ DirectML/CPU แนะนำกรอก 4.0)\n"
                "  - ประเมินค่า MIDI (Estimate MIDI): เลือก 'SOME' หากต้องการเทรนโมเดลระดับเสียง (Pitch) ที่มีความแม่นยำสูง หรือเลือก 'Default (Parselmouth)' หากต้องการความเร็วสูง\n"
                "  - เปิดสวิตช์ 'สำรองไฟล์ .wav/.lab ต้นฉบับอัตโนมัติ' (เปิดไว้เป็นค่าเริ่มต้นใน DELTA SYNTH เพื่อป้องกันไฟล์ต้นฉบับถูกลบ!)"
            ),
        },
        {
            "step": "ขั้นตอนที่ 3: การตั้งค่าโมเดล Acoustic และ Variance (แท็บที่ 3)",
            "summary": "กำหนดพารามิเตอร์ของโมเดล เลือกภาษาของผู้พูด ตั้งค่าพจนานุกรม และขนาด Batch Size",
            "details": (
                "• การเทรน DiffSinger แบ่งเป็น 2 โมเดลหลัก (ต้องสร้าง Config และเทรนแยกกันทีละตัว):\n"
                "  1) เสียง (Acoustic): โมเดลหลักที่สร้างเนื้อเสียงร้องจากตัวโน้ตและคำอ่าน\n"
                "  2) ความแปรปรวน (Variance): โมเดลที่ควบคุมจังหวะความยาวคำอ่าน (Duration), ระดับเสียงเอื้อน (Pitch), ลมหายใจ (Breathiness), พลังงาน (Energy), และความตึงเสียง (Tension)\n"
                "• ตัวอย่างการกรอกข้อมูลในแท็บที่ 3:\n"
                "  - ประเภท (Type): เลือก 'เสียง (Acoustic)' ในรอบแรก (และกลับมาเลือก 'ความแปรปรวน (Variance)' ในรอบที่สอง)\n"
                "  - เลือกโฟลเดอร์ข้อมูลที่จัดรูปแบบแล้ว: เลือกโฟลเดอร์ที่ผ่านการเตรียมข้อมูลจากแท็บที่ 2 (เช่น raw_data/MyThaiSinger)\n"
                "  - เลือกโฟลเดอร์บันทึกจุดตรวจสอบ (Checkpoint): สร้างและเลือกโฟลเดอร์ย่อยใน DiffSinger/checkpoints/ เช่น DiffSinger/checkpoints/thai_aco (ห้ามตั้งชื่อว่า acoustic หรือ variance เฉยๆ แนะนำให้มีชื่อนักร้องนำหน้า)\n"
                "  - เลือกการตั้งค่า (Preset): แนะนำ '4. BRE/ENE + Pitch' หรือ '7. Kitchen Sink' สำหรับคุณภาพระดับสตูดิโอ หรือ '1. Basic functions' สำหรับการทดสอบเร็ว\n"
                "  - ตารางผู้พูด (Speaker / Language / ID): ช่องผู้พูดจะขึ้นชื่อโฟลเดอร์อัตโนมัติ, ช่องภาษาให้เลือก 'th' (ภาษาไทย) หรือ 'other' (ใช้ custom_dict.txt), ช่อง ID กรอก 0 (หากต้องการรวมหลายภาษาเป็นเสียงคนเดียวกัน ให้ตั้ง ID เป็นเลข 0 เหมือนกัน)\n"
                "  - ความถี่ในการบันทึก (Save Interval): กรอก 2000 (บันทึกทุกๆ 2,000 Steps)\n"
                "  - ขนาดแบทช์สูงสุด (Max Batch Size): กดปุ่ม 'คำนวณค่าตามฮาร์ดแวร์อัตโนมัติ' หรือกรอก 4-6 (สำหรับ DirectML/VRAM 4-6GB), 9-12 (สำหรับ VRAM 8-12GB) สำหรับ Acoustic และ 16-24 สำหรับ Variance"
            ),
        },
        {
            "step": "ขั้นตอนที่ 4: การประมวลผลไบนารี (Binarize) และการฝึกสอนโมเดล (Train) (แท็บที่ 4)",
            "summary": "แปลงข้อมูลเป็นไฟล์ไบนารีความเร็วสูง และเริ่มเดินเครื่องฝึกสอน AI พร้อมหน้าจอมอนิเตอร์แบบเรียลไทม์",
            "details": (
                "• ลำดับการกดปุ่มในแท็บที่ 4:\n"
                "  1) กดปุ่ม '1. เลือกการตั้งค่า (Select Config)' -> เลือกไฟล์ acoustic.yaml (หรือชื่อไฟล์ที่บันทึกไว้ใน DiffSinger/configs/)\n"
                "  2) กดปุ่ม '2. เลือกโฟลเดอร์จุดตรวจสอบ (Select Checkpoint Folder)' -> เลือกโฟลเดอร์เดียวกับที่ตั้งค่าไว้ในแท็บที่ 3\n"
                "  3) กดปุ่ม '3a. ประมวลผลข้อมูลเบื้องต้น (Binarize)' -> รอจนแถบสถานะด้านล่างแจ้งเตือนภาษาไทยว่า 'ประมวลผลข้อมูลไบนารีเสร็จสมบูรณ์' (ทำเพียงครั้งเดียวต่อ 1 ชุดข้อมูล)\n"
                "  4) กดปุ่ม '3b. เริ่มการฝึกสอนใหม่ (Start Training)' หรือ 'ฝึกสอนต่อจากจุดเดิม (Resume Training)'\n"
                "• คำแนะนำ: แนะนำให้เทรน Acoustic ประมาณ 100,000 - 160,000 Steps และเทรน Variance ประมาณ 60,000 - 100,000 Steps โดยสามารถเปิดกราฟ TensorBoard ดูความคืบหน้าได้ตลอดเวลา"
            ),
        },
        {
            "step": "ขั้นตอนที่ 5: การส่งออกโมเดลเป็น ONNX และสร้างตัวนักร้อง OpenUtau (แท็บที่ 5 และ 6)",
            "summary": "แปลงไฟล์ Checkpoint (.ckpt) เป็นไฟล์ ONNX และจัดแพ็กเกจโฟลเดอร์นักร้องพร้อมใช้งานในโปรแกรม OpenUtau",
            "details": (
                "• ส่วนบน (ส่งออก ONNX):\n"
                "  1) เลือก 'เสียง (Acoustic)' -> กดเลือกโฟลเดอร์ Checkpoint ของ Acoustic -> กด 'ส่งออกเป็น ONNX'\n"
                "  2) เลือก 'ความแปรปรวน (Variance)' -> กดเลือกโฟลเดอร์ Checkpoint ของ Variance -> กด 'ส่งออกเป็น ONNX'\n"
                "• ส่วนล่าง (สร้างแพ็กเกจนักร้องสำหรับ OpenUtau):\n"
                "  - เลือกโฟลเดอร์ Checkpoint ของ Acoustic และ Variance (เลือกโฟลเดอร์หลัก ไม่ใช่โฟลเดอร์ย่อย onnx)\n"
                "  - ชื่อนักร้อง (Singer Name): กรอกชื่อภาษาอังกฤษหรือตัวเลขโดยไม่เว้นวรรค เช่น DELTA_Thai_Singer_V1\n"
                "  - เลือกตำแหน่งสำหรับบันทึก: เลือกโฟลเดอร์ OpenUtau/Singers หรือโฟลเดอร์ exported_singers\n"
                "  - กดปุ่ม 'เตรียมความพร้อมสำหรับ OpenUtau' ระบบจะสร้างไฟล์ character.txt, character.yaml, dsconfig.yaml และคัดลอกโมเดลทั้งหมดให้พร้อมใช้งานทันที!"
            ),
        },
        {
            "step": "ขั้นตอนที่ 6: การทดสอบเรนเดอร์เสียงร้องอย่างรวดเร็ว (Quick Inference)",
            "summary": "ทดสอบฟังเสียงของโมเดลจากไฟล์โปรเจกต์ .ds ได้ทันทีโดยไม่ต้องเปิดโปรแกรมภายนอก",
            "details": (
                "• กดปุ่ม 'เปิดหน้าต่างทดสอบเสียง (Quick Inference)' ที่แถบด้านบนของโปรแกรม\n"
                "• เลือกโฟลเดอร์ Checkpoint ของ Acoustic และ Variance\n"
                "• ตัวอย่างการกรอกข้อมูล:\n"
                "  - ชื่อผู้พูด (Speaker Name): กรอกชื่อโฟลเดอร์ผู้พูด เช่น speaker_01\n"
                "  - รหัสภาษาหลัก (Language Code): กรอก th หรือ other (ตามที่ตั้งไว้ใน Config)\n"
                "  - ติ๊กช่องพารามิเตอร์ที่ต้องการให้ AI คำนวณใหม่ เช่น dur (ความยาว), pit (ระดับเสียง), bre (ลมหายใจ), ene (พลังงาน)\n"
                "  - เลือกไฟล์ .ds แล้วกด 'เรนเดอร์เสียง (Render Audio)'"
            ),
        },
    ]

    FIELD_EXAMPLES_TABLE = [
        ("จำนวนความเงียบสูงสุดต่อเซกเมนต์ (Max Silences)", "2", "1 ถึง 5 (แนะนำ 2 เพื่อไม่ให้ประโยคยาวหรือสั้นเกินไป)"),
        ("ความยาวสูงสุดของเซกเมนต์ (Max Segment Length)", "6.0", "4.0 (สำหรับ GPU เล็ก/DirectML) หรือ 6.0 - 10.0 (สำหรับ GPU 8GB+)"),
        ("ประเมินค่า MIDI (Estimate MIDI)", "SOME หรือ Default", "เลือก SOME เมื่อต้องการเทรน Pitch ที่แม่นยำสูง"),
        ("ชื่อการตั้งค่าแบบกำหนดเอง (Custom Config Name)", "thai_singer_aco_v1", "ห้ามเว้นวรรคและห้ามใส่นามสกุล .yaml (ระบบเติมให้อัตโนมัติ)"),
        ("ภาษาของผู้พูด (Speaker Language)", "th หรือ other", "ใช้ 'other' หากใช้พจนานุกรมรวม custom_dict.txt"),
        ("รหัสประจำตัวผู้พูด (Speaker ID)", "0", "เริ่มจาก 0 เสมอ (หากมีผู้พูดคนที่ 2 ให้ใส่ 1 หรือใส่ 0 เพื่อรวมเสียง)"),
        ("หน่วยเสียงเพิ่มเติม (Extra Phonemes)", "AP, SP, pau, sil, br", "คั่นแต่ละหน่วยเสียงด้วยเครื่องหมายจุลภาค (,)"),
        ("ความถี่ในการบันทึก (Save Interval)", "2000", "บันทึก Checkpoint ทุกๆ 2,000 Steps (แนะนำ 1000 - 5000)"),
        ("ขนาดแบทช์สูงสุด (Max Batch Size - Acoustic)", "9", "VRAM 4-6GB/DirectML: 4-6 | VRAM 8GB: 9 | VRAM 12GB+: 12-16"),
        ("ขนาดแบทช์สูงสุด (Max Batch Size - Variance)", "24", "VRAM 4-6GB/DirectML: 12-16 | VRAM 8GB+: 24-32"),
        ("ชื่อนักร้อง OpenUtau (Singer Name)", "DELTA_ThaiVocal_01", "ใช้ตัวอักษรภาษาอังกฤษ ตัวเลข และขีดล่าง (_) ห้ามเว้นวรรค"),
    ]


def get_optimal_torch_device(preferred_device=None):
    """
    คืนค่า torch.device ที่เหมาะสมที่สุดโดยไม่จำกัดแค่ CUDA:
    รองรับ NVIDIA CUDA, AMD ROCm/HIP, DirectML (torch_directml สำหรับ AMD/Intel/DX12),
    Apple Silicon MPS, Intel XPU และ CPU Multi-Core Cooperative Mode
    """
    import torch
    if preferred_device is not None:
        return torch.device(preferred_device) if isinstance(preferred_device, str) else preferred_device
    backend = os.environ.get("DELTA_SYNTH_BACKEND", "auto_hybrid").lower()
    if backend == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if backend in ("directml", "auto_hybrid", "hybrid_cpu_gpu"):
        try:
            import torch_directml
            if torch_directml.is_available():
                return torch_directml.device()
        except Exception:
            pass
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")
