# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: difftrainer.py
# Version: 3.1
# Target Folder: root/
# Purpose: DiffSinger AI Training Studio Desktop GUI (Zero-Sprawl Configs, Safe Subprocess Runner & Bilingual Diagnostics).
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================
"""
DELTA SYNTH — DiffSinger AI Training Studio v3.1.0 (difftrainer.py)
ระบบฝึกสอนและสร้างโมเดลเสียงร้อง AI (DiffSinger) แบบครบวงจร
"""

import os
import re
import sys
import csv
import json
import yaml
import time
import shutil
import random
import zipfile
import tempfile
import threading
import webbrowser
import subprocess
from collections import defaultdict
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import customtkinter as ctk
from PIL import Image, ImageTk
from tqdm import tqdm

try:
    from CTkToolTip import CTkToolTip
except ImportError:
    class CTkToolTip:
        def __init__(self, widget, message="", **kwargs):
            self.widget = widget
            self.message = message

try:
    from ezlocalizr import ezlocalizr
except ImportError:
    ezlocalizr = None

try:
    import delta_core
except ImportError:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("delta_core", os.path.join(os.path.abspath(os.path.dirname(__file__)), "delta_core.py"))
    delta_core = _ilu.module_from_spec(_spec)
    sys.modules["delta_core"] = delta_core
    _spec.loader.exec_module(delta_core)
from delta_core import (
    MAIN_PATH,
    APP_NAME,
    APP_VERSION,
    APP_RELEASE_DATE,
    LocalPathManager,
    HardwareAccelerator,
    ThaiErrorDiagnostics,
    ThaiTutorialGuide,
    safe_chdir,
    is_windows,
    is_linux,
    is_macos,
)
from utils.bilingual_logger import (
    ensure_utf8_stdio,
    log_error,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()


def _write_yaml_atomic(target_path: str, data: dict) -> str:
    """Atomically writes UTF-8 YAML via temp sibling + os.replace."""
    try:
        from utils.hparams import write_yaml_atomic
        return str(write_yaml_atomic(target_path, data))
    except (ImportError, AttributeError):
        parent = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".cfg_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                yaml.safe_dump(data, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)
            os.replace(tmp_name, target_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target_path


def _conda_env_exists(conda_path_str: str, env_name: str) -> bool:
    """Checks whether the target Conda environment exists on disk to avoid broken activations."""
    if not env_name:
        return False
    if conda_path_str and conda_path_str != "conda" and os.path.exists(conda_path_str):
        norm = os.path.normpath(conda_path_str)
        # Windows: <root>/condabin/conda.bat -> <root>/envs/<env_name>
        # Unix:    <root>/etc/profile.d/conda.sh -> <root>/envs/<env_name>
        if norm.endswith(os.path.join("condabin", "conda.bat")):
            conda_root = os.path.dirname(os.path.dirname(norm))
        elif norm.endswith(os.path.join("etc", "profile.d", "conda.sh")):
            conda_root = os.path.dirname(os.path.dirname(os.path.dirname(norm)))
        else:
            conda_root = os.path.dirname(norm)
        if os.path.isdir(os.path.join(conda_root, "envs", env_name)):
            return True
    return False


def _wrap_conda_command(cmd: str, conda_path_str: str, env_name: str, windows: bool) -> str:
    """Safely wraps a command for Conda activation WITHOUT the buggy `&& cmd || cmd` double-execution.
    On Linux/macOS, sources `conda.sh` properly instead of executing it as a binary.
    Falls back cleanly to running `cmd` directly when the Conda env does not exist.
    """
    if not _conda_env_exists(conda_path_str, env_name):
        return cmd
    if windows:
        return f'call "{conda_path_str}" activate {env_name} && {cmd}'
    if conda_path_str.endswith("conda.sh"):
        return f'source "{conda_path_str}" && conda activate {env_name} && {cmd}'
    return f'eval "$(conda shell.bash hook)" && conda activate {env_name} && {cmd}'


def _resolve_exp_name_from_dir(ckpt_dir: str, checkpoints_root: str) -> str:
    """Extracts the DiffSinger experiment name relative to checkpoints/ (never an absolute path)."""
    if not ckpt_dir:
        return ""
    abs_ckpt = os.path.abspath(ckpt_dir)
    abs_root = os.path.abspath(checkpoints_root)
    try:
        rel = os.path.relpath(abs_ckpt, abs_root)
        if not rel.startswith("..") and rel != ".":
            return rel.replace("\\", "/")
    except ValueError:
        pass
    return os.path.basename(abs_ckpt)


# Initialize deterministic paths & directories
os.chdir(MAIN_PATH)
main_path = MAIN_PATH
version = APP_VERSION
releasedate = APP_RELEASE_DATE

path_mgr = LocalPathManager(MAIN_PATH)
path_mgr.ensure_all_directories()
hw_mgr = HardwareAccelerator()
hw_info = hw_mgr.detect_all_hardware()

if os.path.exists(path_mgr.theme_file):
    try:
        ctk.set_default_color_theme(path_mgr.theme_file)
    except Exception:
        pass

conda_path = path_mgr.resolve_conda_path()

# Load GUI settings (defaults to Thai language 'TH-th' and 'auto_hybrid' hardware)
guisettings = {
    "lang": "TH-th",
    "hardware_mode": "auto_hybrid",
    "auto_backup_raw": True,
    "fullscreen_mode": True,
}
if os.path.exists(path_mgr.guisettings_file):
    try:
        with open(path_mgr.guisettings_file, "r", encoding="utf-8") as c:
            loaded_cfg = yaml.safe_load(c)
            if isinstance(loaded_cfg, dict):
                guisettings.update(loaded_cfg)
    except yaml.YAMLError:
        print("ไม่พบไฟล์ตั้งค่าเริ่มต้น ใช้ค่าเริ่มต้นภาษาไทย (TH-th)")

# Load custom bundled fonts safely
for _font_name in ["RedHatDisplay-Regular.ttf", "MPLUS2-Regular.ttf", "NotoSansSC-Regular.ttf", "NotoSansTC-Regular.ttf"]:
    _font_path = os.path.join(main_path, "assets", _font_name)
    if os.path.exists(_font_path):
        try:
            ctk.FontManager.load_font(_font_path)
        except Exception:
            pass

font_th = "Leelawadee UI" if is_windows() else ("Noto Sans Thai" if is_linux() else "SF Display")
font_en = "Red Hat Display"
font_jp = "M PLUS 2"
font_cn = "Noto Sans SC"
font_tw = "Noto Sans TC"

# Safe initialized module-level state variables for backwards compatibility
all_shits_not_wav_n_lab = "raw_data/diffsinger_db"
data_folder = ""
ckpt_save_dir = ""
configpath = ""
onnx_folder_dir = ""
aco_folder_dir = ""
aco_folder_onnx = ""
aco_config = ""
var_folder_dir = ""
var_folder_onnx = ""
var_config = ""
dur_folder_dir = ""
dur_folder_onnx = ""
dur_config = ""
pitch_folder_dir = ""
pitch_folder_onnx = ""
pitch_config = ""
ou_export_location = path_mgr.openutau_export_dir


class ResilientLocalizer:
    """
    ตัวจัดการภาษาอัจฉริยะที่ทำงานร่วมกับ ezlocalizr และรองรับไฟล์ภาษาไทย TH-th.yaml ทั้งในโฟลเดอร์ strings/ และโฟลเดอร์หลัก
    """
    def __init__(self, language="TH-th", string_path="strings", default_lang="en_US"):
        self.language = language
        self.string_path = string_path
        self.default_lang = default_lang
        self.active_dict = {}
        self.fallback_dict = {}
        self.lang_list = ["TH-th", "en_US", "jp-JP", "zh-CN", "zh-TW", "es_ES", "pt-BR", "sv-SE", "tl_PH"]
        self._scan_languages()
        self.load_lang(language)

    def _scan_languages(self):
        sdir = os.path.join(MAIN_PATH, self.string_path)
        if os.path.exists(sdir):
            found = [os.path.splitext(f)[0] for f in os.listdir(sdir) if f.endswith(".yaml")]
            if "TH-th" not in found and os.path.exists(os.path.join(MAIN_PATH, "TH-th.yaml")):
                found.insert(0, "TH-th")
            if found:
                # Keep TH-th and en_US at top of list
                ordered = []
                for pref in ["TH-th", "en_US"]:
                    if pref in found:
                        ordered.append(pref)
                for item in sorted(found):
                    if item not in ordered:
                        ordered.append(item)
                self.lang_list = ordered

    def load_lang(self, lang_code: str):
        self.language = lang_code
        def_file = os.path.join(MAIN_PATH, self.string_path, f"{self.default_lang}.yaml")
        if os.path.exists(def_file):
            try:
                with open(def_file, "r", encoding="utf-8") as f:
                    self.fallback_dict = yaml.safe_load(f) or {}
            except Exception:
                self.fallback_dict = {}

        candidates = [
            os.path.join(MAIN_PATH, self.string_path, f"{lang_code}.yaml"),
            os.path.join(MAIN_PATH, f"{lang_code}.yaml"),
        ]
        if lang_code.lower().startswith("th"):
            candidates.append(os.path.join(MAIN_PATH, self.string_path, "TH-th.yaml"))
            candidates.append(os.path.join(MAIN_PATH, "TH-th.yaml"))

        loaded = {}
        for cpath in candidates:
            if os.path.exists(cpath):
                try:
                    with open(cpath, "r", encoding="utf-8") as f:
                        loaded = yaml.safe_load(f) or {}
                    break
                except Exception:
                    pass
        self.active_dict = loaded

    def __call__(self, key: str) -> str:
        val = self.active_dict.get(key)
        if val is not None:
            return str(val)
        val_fb = self.fallback_dict.get(key)
        if val_fb is not None:
            return str(val_fb)
        return key


def safe_int(val_str, default: int) -> int:
    try:
        cleaned = str(val_str).strip()
        if not cleaned:
            return default
        return max(1, int(float(cleaned)))
    except Exception:
        return default


def safe_float(val_str, default: float) -> float:
    try:
        cleaned = str(val_str).strip()
        if not cleaned:
            return default
        return max(0.1, float(cleaned))
    except Exception:
        return default


class tabview(ctk.CTkTabview):
    """
    หน้าต่างแท็บหลักของ DELTA SYNTH — DiffSinger AI Training Studio v3.0.0
    ออกแบบให้รองรับหน้าจอกว้างเต็มจอ แสดงคำแนะนำภาษาไทย ตัวอย่างการกรอกข้อมูล และปุ่มลัดครบทุกขั้นตอน
    """

    def __init__(self, master, app_ref=None, **kwargs):
        super().__init__(master, **kwargs)
        self.app_ref = app_ref
        os.chdir(main_path)

        self.all_shits = r""
        self.data_folder = r""
        self.ckpt_save_dir = r""
        self.trainselect_option = r""
        self.vocoder_onnx = r""
        self.spk_info = {}
        self.binary_save_dir = os.path.join(path_mgr.diffsinger_ckpts_dir, "binary")
        self.current_process = None
        self.is_running_task = False

        self.lang = ctk.StringVar(value=guisettings.get("lang", "TH-th"))
        self.hw_mode = ctk.StringVar(value=guisettings.get("hardware_mode", "auto_hybrid"))
        self.auto_backup_var = tk.BooleanVar(value=bool(guisettings.get("auto_backup_raw", True)))

        self.L = ResilientLocalizer(
            language=self.lang.get(),
            string_path="strings",
            default_lang="en_US",
        )
        self._configure_fonts(self.lang.get())

        # Create 7 structured tabs
        self.tab1_name = self.L("tab_ttl_1")
        self.tab2_name = self.L("tab_ttl_2")
        self.tab3_name = self.L("tab_ttl_3")
        self.tab4_name = self.L("tab_ttl_4")
        self.tab5_name = self.L("tab_ttl_5")
        self.tab6_name = self.L("tab_ttl_6")
        self.tab7_name = self.L("tab_ttl_7")

        for tname in [
            self.tab1_name,
            self.tab2_name,
            self.tab3_name,
            self.tab4_name,
            self.tab5_name,
            self.tab6_name,
            self.tab7_name,
        ]:
            self.add(tname)
            self.tab(tname).grid_columnconfigure((0, 1, 2), weight=1)

        for button in self._segmented_button._buttons_dict.values():
            button.configure(font=self.font_bold, height=36)

        # Load logo if available
        logo_path = os.path.join(main_path, "assets", "difftrainerlogo.png")
        if os.path.exists(logo_path):
            self.logo = ctk.CTkImage(
                light_image=Image.open(logo_path),
                dark_image=Image.open(logo_path),
                size=(360, 125),
            )
        else:
            self.logo = None

        self._build_tab1_system_and_hardware()
        self._build_tab2_data_prep()
        self._build_tab3_configuration()
        self._build_tab4_preprocess_and_train()
        self._build_tab5_export_basic()
        self._build_tab6_export_advanced()
        self._build_tab7_thai_tutorial_and_examples()

    def _configure_fonts(self, lang_code: str):
        if lang_code.lower().startswith("th"):
            self.font = ctk.CTkFont(family=font_th, size=14)
            self.font_bold = ctk.CTkFont(family=font_th, size=15, weight="bold")
            self.font_header = ctk.CTkFont(family=font_th, size=18, weight="bold")
            self.font_ul = ctk.CTkFont(family=font_th, size=14, underline=True)
        elif lang_code in ["jp-JP"]:
            self.font = ctk.CTkFont(family=font_jp, size=14)
            self.font_bold = ctk.CTkFont(family=font_jp, size=15, weight="bold")
            self.font_header = ctk.CTkFont(family=font_jp, size=18, weight="bold")
            self.font_ul = ctk.CTkFont(family=font_jp, size=14, underline=True)
        elif lang_code in ["zh-CN"]:
            self.font = ctk.CTkFont(family=font_cn, size=15)
            self.font_bold = ctk.CTkFont(family=font_cn, size=16, weight="bold")
            self.font_header = ctk.CTkFont(family=font_cn, size=18, weight="bold")
            self.font_ul = ctk.CTkFont(family=font_cn, size=15, underline=True)
        elif lang_code in ["zh-TW"]:
            self.font = ctk.CTkFont(family=font_tw, size=15)
            self.font_bold = ctk.CTkFont(family=font_tw, size=16, weight="bold")
            self.font_header = ctk.CTkFont(family=font_tw, size=18, weight="bold")
            self.font_ul = ctk.CTkFont(family=font_tw, size=15, underline=True)
        else:
            self.font = ctk.CTkFont(family=font_en, size=14)
            self.font_bold = ctk.CTkFont(family=font_en, size=15, weight="bold")
            self.font_header = ctk.CTkFont(family=font_en, size=18, weight="bold")
            self.font_ul = ctk.CTkFont(family=font_en, size=14, underline=True)

    # ==========================================================================
    # Logging & Status Notification Helpers (Thai Status & Error Diagnostics)
    # ==========================================================================
    def notify_status(self, message_th: str, level: str = "info", progress: float = None):
        if self.app_ref:
            self.app_ref.update_status_banner(message_th, level=level, progress=progress)
        else:
            print(f"[{level.upper()}] {message_th}")

    def log_console(self, text: str):
        if self.app_ref:
            self.app_ref.append_log(text)
        else:
            print(text)

    def show_diagnostic_error(self, error_text: str, stage_name: str):
        diag = ThaiErrorDiagnostics.analyze_error(error_text, stage_name)
        self.notify_status(f"พบข้อผิดพลาดในขั้นตอน '{stage_name}': {diag['title']}", level="error", progress=0.0)
        log_error(
            f"{diag['title']} ({diag['stage']}): {diag['cause']}",
            f"Stage '{diag['stage']}' failed: {diag['title']}",
            code="DS-GUI-ERR",
            fix_th=diag["solution"],
            fix_en="Review the Live Process Console log and apply the suggested fix.",
        )
        report = (
            f"============================================================\n"
            f"❌ [แจ้งเตือนข้อผิดพลาด]: {diag['title']}\n"
            f"📌 [ขั้นตอนที่เกิดปัญหา]: {diag['stage']}\n"
            f"🔍 [สาเหตุของปัญหา]: {diag['cause']}\n"
            f"🛠️ [วิธีการแก้ไขปัญหา]:\n{diag['solution']}\n"
            f"============================================================"
        )
        self.log_console(report)

        # Offer automatic repair if applicable
        if diag["auto_fix_type"] in ("reduce_batch_size", "ensure_dirs", "switch_to_hybrid_hardware", "reset_numeric_defaults"):
            ask_msg = (
                f"{diag['title']}\n\n"
                f"สาเหตุ:\n{diag['cause']}\n\n"
                f"วิธีแก้ไข:\n{diag['solution']}\n\n"
                f"ต้องการให้ระบบ DELTA SYNTH ดำเนินการแก้ไขปัญหาเบื้องต้นให้อัตโนมัติทันทีหรือไม่?"
            )
            if messagebox.askyesno("ระบบวิเคราะห์และซ่อมแซมข้อผิดพลาด (DELTA SYNTH Auto-Fix)", ask_msg):
                self.apply_auto_fix(diag["auto_fix_type"])
        else:
            messagebox.showerror(
                diag["title"],
                f"สาเหตุ:\n{diag['cause']}\n\nวิธีแก้ไข:\n{diag['solution']}",
            )

    def apply_auto_fix(self, fix_type: str):
        if fix_type == "reduce_batch_size":
            cur_b = safe_int(self.batch_str.get(), 9)
            new_b = max(2, cur_b // 2)
            self.batch_str.set(str(new_b))
            self.batchslider.set(new_b)
            self.notify_status(f"ซ่อมแซมอัตโนมัติสำเร็จ: ลดขนาด Max Batch Size เป็น {new_b} เพื่อป้องกันหน่วยความจำล้น (OOM)", level="success")
        elif fix_type == "ensure_dirs":
            res = path_mgr.ensure_all_directories()
            self.notify_status(res["summary_th"], level="success")
        elif fix_type == "switch_to_hybrid_hardware":
            self.hw_mode.set("auto_hybrid")
            self.save_gui_settings()
            self.notify_status("สลับโหมดเป็น 'อัตโนมัติ: CPU + การ์ดจอทำงานร่วมกัน (Hybrid)' สำเร็จ!", level="success")
        elif fix_type == "reset_numeric_defaults":
            self.maxsil_str.set("2")
            self.maxseg_str.set("6.0")
            self.saveint_str.set("2000")
            self.batch_str.set(str(hw_info.get("recommended_batch_acoustic", 9)))
            self.notify_status("รีเซ็ตตัวเลขในช่องกรอกกลับเป็นค่ามาตรฐานที่ปลอดภัยเรียบร้อยแล้ว", level="success")

    def save_gui_settings(self):
        guisettings["lang"] = self.lang.get()
        guisettings["hardware_mode"] = self.hw_mode.get()
        guisettings["auto_backup_raw"] = bool(self.auto_backup_var.get())
        try:
            with open(path_mgr.guisettings_file, "w", encoding="utf-8") as f:
                yaml.dump(guisettings, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        except Exception as e:
            self.log_console(f"หมายเหตุ: ไม่สามารถบันทึก guisettings.yaml: {e}")

    # ==========================================================================
    # Non-Blocking Background Command Runner (CPU + GPU Cooperative Execution)
    # ==========================================================================
    def _execute_command_streaming(self, cmd: str, env_name: str = "difftrainerA", cwd: str = None, stage_name: str = "การประมวลผล") -> bool:
        """
        รันคำสั่งผ่านสภาพแวดล้อม Conda (หรือ Python ของระบบหากไม่มี Conda)
        ป้องกันการรันซ้ำ (&& ||) และรองรับการ source conda.sh บน Linux/macOS อย่างถูกต้อง
        """
        exec_env = hw_mgr.build_execution_env(self.hw_mode.get())
        target_cwd = cwd or main_path
        wrapped_cmd = _wrap_conda_command(cmd, conda_path, env_name, windows=is_windows())

        self.log_console(f"▶ [เริ่มขั้นตอน: {stage_name}] (โหมดฮาร์ดแวร์: {self.hw_mode.get()} | โฟลเดอร์: {target_cwd})")
        self.log_console(f"  คำสั่ง: {cmd}")
        log_info(
            f"เริ่มขั้นตอน '{stage_name}' ใน {target_cwd}",
            f"Running stage '{stage_name}' in {target_cwd}: {cmd}",
            code="DS-GUI-RUN",
        )

        try:
            popen_kwargs = dict(
                shell=True,
                cwd=target_cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=exec_env,
            )
            if not is_windows() and os.path.exists("/bin/bash"):
                popen_kwargs["executable"] = "/bin/bash"

            proc = subprocess.Popen(wrapped_cmd, **popen_kwargs)
            self.current_process = proc
            captured_lines = []
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if not line:
                    continue
                captured_lines.append(line)
                if self.app_ref:
                    self.app_ref.after(0, self.log_console, line)
                    step_match = re.search(r"(step|steps|epoch)\s*[:=]?\s*(\d+)", line, re.IGNORECASE)
                    if step_match:
                        self.app_ref.after(
                            0,
                            lambda m=step_match, s=stage_name: self.notify_status(
                                f"กำลังดำเนินการ [{s}] — {m.group(1).capitalize()}: {m.group(2)} (CPU + การ์ดจอทำงานร่วมกันปกติ)",
                                level="running",
                            ),
                        )
            proc.wait()
            self.current_process = None
            if proc.returncode != 0:
                err_tail = "\n".join(captured_lines[-25:])
                if self.app_ref:
                    self.app_ref.after(0, self.show_diagnostic_error, err_tail, stage_name)
                return False
            return True
        except Exception as e:
            self.current_process = None
            if self.app_ref:
                self.app_ref.after(0, self.show_diagnostic_error, str(e), stage_name)
            return False

    def stop_active_process(self):
        """หยุดกระบวนการที่กำลังรันอยู่ทันทีจากปุ่มบนหน้าจอ UI"""
        if self.current_process and self.current_process.poll() is None:
            try:
                self.current_process.terminate()
                self.notify_status("สั่งหยุดกระบวนการทำงานเรียบร้อยแล้ว (ข้อมูล Checkpoint ล่าสุดยังคงปลอดภัย)", level="warning", progress=0.0)
                self.log_console("⏹ [ผู้ใช้สั่งหยุดการทำงาน] ยุติโปรเซสย่อยอย่างปลอดภัย")
            except Exception as e:
                self.log_console(f"ข้อผิดพลาดขณะหยุดโปรเซส: {e}")
        else:
            self.notify_status("ขณะนี้ไม่มีกระบวนการที่กำลังทำงานอยู่", level="info")

    # Legacy wrappers preserved for compatibility
    def run_cmdA(self, cmd: str, stage_name: str = "ประมวลผลผ่านสภาพแวดล้อม A"):
        return self._execute_command_streaming(cmd, env_name="difftrainerA", stage_name=stage_name)

    def run_cmdB(self, cmd: str, stage_name: str = "ส่งออกโมเดลผ่านสภาพแวดล้อม B"):
        return self._execute_command_streaming(cmd, env_name="difftrainerB", stage_name=stage_name)

    # ==========================================================================
    # TAB 1: ระบบและฮาร์ดแวร์ (System, Universal Hardware & Tools Center)
    # ==========================================================================
    def _build_tab1_system_and_hardware(self):
        t1 = self.tab(self.tab1_name)
        t1.grid_columnconfigure((0, 1, 2), weight=1)

        # Top Branding Card
        brand_card = ctk.CTkFrame(t1)
        brand_card.grid(row=0, column=0, columnspan=3, sticky="ew", padx=16, pady=(10, 8))
        brand_card.grid_columnconfigure(1, weight=1)

        if self.logo:
            lbl_logo = ctk.CTkLabel(brand_card, text="", image=self.logo)
            lbl_logo.grid(row=0, column=0, rowspan=3, padx=20, pady=10)

        ctk.CTkLabel(
            brand_card,
            text=f"DELTA SYNTH — DiffSinger AI Training Studio ({self.L('vers')} {version} | {releasedate})",
            font=self.font_header,
            text_color="#18CFEF",
        ).grid(row=0, column=1, padx=14, pady=(12, 4), sticky="w")

        ctk.CTkLabel(
            brand_card,
            text=(
                "ระบบฝึกสอนโมเดลเสียงร้อง AI แบบไม่จำกัดฮาร์ดแวร์: รองรับทั้ง NVIDIA CUDA, AMD DirectML, AMD ROCm/HIP, "
                "Intel Arc, Apple Silicon MPS และโหมดประสานงาน CPU + การ์ดจอ (Hybrid Cooperative Pipeline) ตั้งแต่ต้นจนจบ"
            ),
            font=self.font,
            text_color="#CBD5E1",
            wraplength=920,
            justify="left",
        ).grid(row=1, column=1, padx=14, pady=2, sticky="w")

        cred_row = ctk.CTkFrame(brand_card, fg_color="transparent")
        cred_row.grid(row=2, column=1, padx=14, pady=(4, 10), sticky="w")

        lbl_front = ctk.CTkLabel(cred_row, text=f"{self.L('cred_front')} DELTA SYNTH & Aster", font=self.font_ul, text_color="#38BDF8")
        lbl_front.grid(row=0, column=0, padx=(0, 20))
        lbl_front.bind("<Button-1>", lambda e: self.credit("https://github.com/agentasteriski"))

        lbl_back = ctk.CTkLabel(cred_row, text=f"{self.L('cred_back')} DELTA SYNTH Hybrid Engine & Ghin", font=self.font_ul, text_color="#38BDF8")
        lbl_back.grid(row=0, column=1, padx=(0, 20))
        lbl_back.bind("<Button-1>", lambda e: self.credit("https://github.com/MLo7Ghinsan"))

        # Universal Hardware Control Card
        hw_card = ctk.CTkFrame(t1)
        hw_card.grid(row=1, column=0, columnspan=3, sticky="ew", padx=16, pady=8)
        hw_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            hw_card,
            text="⚡ ศูนย์ควบคุมฮาร์ดแวร์และการทำงานร่วมกันระหว่าง CPU + การ์ดจอ (Universal Hardware & Hybrid Engine)",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, columnspan=4, padx=16, pady=(10, 6), sticky="w")

        ctk.CTkLabel(hw_card, text="เลือกโหมดการประมวลผล:", font=self.font_bold).grid(row=1, column=0, padx=16, pady=6, sticky="w")

        mode_names = [f"{code} — {desc}" for code, desc in HardwareAccelerator.MODES]
        self.hw_display_var = ctk.StringVar(value=mode_names[0])
        for m_code, m_desc in HardwareAccelerator.MODES:
            if m_code == self.hw_mode.get():
                self.hw_display_var.set(f"{m_code} — {m_desc}")
                break

        self.hw_selector = ctk.CTkComboBox(
            hw_card,
            values=mode_names,
            variable=self.hw_display_var,
            command=self._on_select_hardware_mode,
            font=self.font,
            dropdown_font=self.font,
            width=540,
        )
        self.hw_selector.grid(row=1, column=1, padx=8, pady=6, sticky="ew")

        btn_probe = ctk.CTkButton(
            hw_card,
            text="🔍 สแกนฮาร์ดแวร์และปรับจูน CPU+GPU อัตโนมัติ",
            command=self.probe_and_optimize_hardware,
            font=self.font_bold,
            width=280,
        )
        btn_probe.grid(row=1, column=2, padx=12, pady=6)

        self.hw_detail_lbl = ctk.CTkLabel(
            hw_card,
            text=hw_mgr.format_hardware_summary_th(self.hw_mode.get()),
            font=self.font,
            text_color="#10B981",
            wraplength=1200,
            justify="left",
        )
        self.hw_detail_lbl.grid(row=2, column=0, columnspan=4, padx=16, pady=(2, 10), sticky="w")

        # Tool Installation, Path Repair & Language Management Card
        action_card = ctk.CTkFrame(t1)
        action_card.grid(row=2, column=0, columnspan=3, sticky="nsew", padx=16, pady=8)
        action_card.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(
            action_card,
            text="🛠️ การจัดการระบบ โฟลเดอร์เครื่องมือ Local DiffSinger AI และภาษาของโปรแกรม",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, columnspan=4, padx=16, pady=(10, 8), sticky="w")

        btn_update = ctk.CTkButton(
            action_card,
            text="⬇️ " + self.L("update"),
            command=self.dl_update_async,
            font=self.font_bold,
            height=42,
            fg_color="#059669",
            hover_color="#10B981",
        )
        btn_update.grid(row=1, column=0, padx=12, pady=8, sticky="ew")
        CTkToolTip(btn_update, message=self.L("update2"), font=self.font)

        btn_repair = ctk.CTkButton(
            action_card,
            text="🔧 ตรวจสอบและซ่อมแซมโฟลเดอร์/ไฟล์ตั้งต้นอัตโนมัติ",
            command=self.repair_all_local_paths,
            font=self.font_bold,
            height=42,
        )
        btn_repair.grid(row=1, column=1, padx=12, pady=8, sticky="ew")

        btn_sample = ctk.CTkButton(
            action_card,
            text="📁 สร้างโฟลเดอร์ raw_data ตัวอย่างพร้อมคู่มือ",
            command=self.create_sample_raw_folder,
            font=self.font_bold,
            height=42,
        )
        btn_sample.grid(row=1, column=2, padx=12, pady=8, sticky="ew")

        btn_changelog = ctk.CTkButton(
            action_card,
            text="📜 " + self.L("changelog"),
            command=lambda: self.credit("https://github.com/agentasteriski/DiffTrainer/blob/multidict/changelog.md"),
            font=self.font,
            height=42,
        )
        btn_changelog.grid(row=1, column=3, padx=12, pady=8, sticky="ew")

        # Language Selector Row
        lang_row = ctk.CTkFrame(action_card, fg_color="transparent")
        lang_row.grid(row=2, column=0, columnspan=4, padx=12, pady=(6, 12), sticky="ew")
        lang_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(lang_row, text="🌐 เลือกภาษาที่แสดงผล (Display Language):", font=self.font_bold).grid(row=0, column=0, padx=8, sticky="w")
        self.langselect = ctk.CTkComboBox(
            lang_row,
            values=self.L.lang_list,
            command=lambda x: self.refresh(self.lang.get(), master=self.master),
            variable=self.lang,
            font=self.font,
            width=220,
        )
        self.langselect.grid(row=0, column=1, padx=8, sticky="w")
        ctk.CTkLabel(lang_row, text=self.L("restart"), font=self.font, text_color="#94A3B8").grid(row=0, column=2, padx=8, sticky="e")

    def _on_select_hardware_mode(self, choice_str: str):
        code = choice_str.split("—")[0].strip()
        self.hw_mode.set(code)
        self.save_gui_settings()
        summary = hw_mgr.format_hardware_summary_th(code)
        self.hw_detail_lbl.configure(text=summary)
        self.notify_status(f"เปลี่ยนโหมดการประมวลผลเป็น '{code}' เรียบร้อยแล้ว ({summary})", level="success")

    def probe_and_optimize_hardware(self):
        global hw_info
        hw_info = hw_mgr.detect_all_hardware()
        summary = hw_mgr.format_hardware_summary_th(self.hw_mode.get())
        self.hw_detail_lbl.configure(text=summary)
        if os.path.exists(path_mgr.diffsinger_dir):
            patched = hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
            self.log_console(f"[ปรับจูนฮาร์ดแวร์] แพตช์ไฟล์ DiffSinger รองรับทุกฮาร์ดแวร์แล้ว {len(patched)} รายการ")
        self.notify_status(f"สแกนฮาร์ดแวร์สำเร็จ! {summary}", level="success")

    def repair_all_local_paths(self):
        res = path_mgr.ensure_all_directories()
        if os.path.exists(path_mgr.diffsinger_dir):
            hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
        self.notify_status(res["summary_th"], level="success")
        self.log_console(f"[ซ่อมแซมโฟลเดอร์ระบบ] {res['summary_th']} | Base Path: {res['base_path']}")
        messagebox.showinfo("ตรวจสอบและซ่อมแซมระบบเสร็จสมบูรณ์", res["summary_th"])

    def create_sample_raw_folder(self):
        sample_path = path_mgr.create_sample_workspace()
        self.all_shits = sample_path
        if hasattr(self, "raw_path_lbl"):
            self.raw_path_lbl.configure(text=f"โฟลเดอร์ข้อมูลดิบที่เลือก: {sample_path}")
        self.notify_status(f"สร้างโฟลเดอร์ตัวอย่างพร้อมไฟล์คำแนะนำที่ '{sample_path}' เรียบร้อยแล้ว!", level="success")
        messagebox.showinfo(
            "สร้างโฟลเดอร์ตัวอย่างสำเร็จ",
            f"ระบบได้สร้างโฟลเดอร์ตัวอย่างไว้ที่:\n{sample_path}\n\n"
            "คุณสามารถนำไฟล์ .wav และ .lab ไปวางในโฟลเดอร์ย่อย speaker_01 แล้วเริ่มใช้งานแท็บที่ 2 ได้ทันที!",
        )

    # ==========================================================================
    # TAB 2: การเตรียมข้อมูล (Data Preparation & Segmentation)
    # ==========================================================================
    def _build_tab2_data_prep(self):
        t2 = self.tab(self.tab2_name)
        t2.grid_columnconfigure((0, 1), weight=1)

        # Step Guide & Input Examples Banner
        guide2 = ctk.CTkFrame(t2)
        guide2.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(10, 6))
        guide2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            guide2,
            text=(
                "💡 คำแนะนำขั้นตอนที่ 2 (การเตรียมข้อมูล): นำโฟลเดอร์ที่มีไฟล์เสียงร้อง (.wav) คู่กับไฟล์ป้ายกำกับ (.lab) มาตัดแบ่งท่อนและคำนวณโน้ต MIDI\n"
                "📌 ตัวอย่างการกรอกข้อมูล: จำนวนความเงียบสูงสุด = 2 | ความยาวเซกเมนต์สูงสุด = 6.0 วินาที (หรือ 4.0 สำหรับการ์ดจอเล็ก/DirectML) | ประเมิน MIDI = SOME"
            ),
            font=self.font,
            text_color="#38BDF8",
            justify="left",
        ).grid(row=0, column=0, padx=14, pady=8, sticky="w")

        btn_preset2 = ctk.CTkButton(
            guide2,
            text="✨ กรอกค่าแนะนำอัตโนมัติ (Auto-Fill)",
            command=self.autofill_tab2_defaults,
            font=self.font_bold,
            width=240,
        )
        btn_preset2.grid(row=0, column=1, padx=14, pady=8)

        # Left Panel: Sliders & Numeric Inputs (Safe StringVar + Slider sync to avoid TclError)
        left2 = ctk.CTkFrame(t2)
        left2.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=6)
        left2.grid_columnconfigure(0, weight=1)

        # 1. Max Silences per Segment
        f_sil = ctk.CTkFrame(left2)
        f_sil.grid(row=0, column=0, sticky="ew", padx=12, pady=10)
        f_sil.grid_columnconfigure(0, weight=1)

        lbl_sil = ctk.CTkLabel(f_sil, text=self.L("silperseg") + " (ตัวอย่าง: 2)", font=self.font_bold)
        lbl_sil.grid(row=0, column=0, padx=12, pady=(8, 2), sticky="w")
        CTkToolTip(lbl_sil, message=self.L("silperseg2"), font=self.font)

        global max_sil
        max_sil = tk.IntVar(value=2)
        self.maxsil_str = tk.StringVar(value="2")

        self.maxsil_slider = ctk.CTkSlider(
            f_sil,
            from_=1,
            to=10,
            number_of_steps=9,
            command=lambda v: self.maxsil_str.set(str(int(round(v)))),
        )
        self.maxsil_slider.set(2)
        self.maxsil_slider.grid(row=1, column=0, padx=12, pady=6, sticky="ew")

        self.maxsil_box = ctk.CTkEntry(f_sil, textvariable=self.maxsil_str, width=90, font=self.font_bold)
        self.maxsil_box.grid(row=1, column=1, padx=12, pady=6)

        # 2. Max Segment Length (Seconds)
        f_seg = ctk.CTkFrame(left2)
        f_seg.grid(row=1, column=0, sticky="ew", padx=12, pady=10)
        f_seg.grid_columnconfigure(0, weight=1)

        lbl_seg = ctk.CTkLabel(f_seg, text=self.L("length_seg") + " (ตัวอย่าง: 6.0 วินาที)", font=self.font_bold)
        lbl_seg.grid(row=0, column=0, padx=12, pady=(8, 2), sticky="w")
        CTkToolTip(lbl_seg, message=self.L("length_seg2"), font=self.font)

        global max_seg_ln
        max_seg_ln = tk.DoubleVar(value=6.0)
        self.maxseg_str = tk.StringVar(value="6.0")

        self.maxseg_slider = ctk.CTkSlider(
            f_seg,
            from_=2.0,
            to=20.0,
            number_of_steps=36,
            command=lambda v: self.maxseg_str.set(f"{round(float(v), 1)}"),
        )
        self.maxseg_slider.set(6.0)
        self.maxseg_slider.grid(row=1, column=0, padx=12, pady=6, sticky="ew")

        self.maxseg_box = ctk.CTkEntry(f_seg, textvariable=self.maxseg_str, width=90, font=self.font_bold)
        self.maxseg_box.grid(row=1, column=1, padx=12, pady=6)

        # Auto-Backup Switch (Protects raw .wav and .lab files from deletion!)
        f_bak = ctk.CTkFrame(left2)
        f_bak.grid(row=2, column=0, sticky="ew", padx=12, pady=10)
        self.backup_switch = ctk.CTkSwitch(
            f_bak,
            text="🛡️ สำรองไฟล์ .wav และ .lab ต้นฉบับไว้ใน backups/ อัตโนมัติก่อนตัดแบ่ง (แนะนำให้เปิดเสมอ)",
            variable=self.auto_backup_var,
            command=self.save_gui_settings,
            font=self.font_bold,
        )
        self.backup_switch.grid(row=0, column=0, padx=12, pady=10, sticky="w")

        # Right Panel: MIDI Estimation, Breath Detection & Folder Selection
        right2 = ctk.CTkFrame(t2)
        right2.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=6)
        right2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right2, text=self.L("estmidi"), font=self.font_bold, text_color="#18CFEF").grid(row=0, column=0, padx=14, pady=(10, 4), sticky="w")

        self.midiframe = ctk.CTkFrame(right2)
        self.midiframe.grid(row=1, column=0, sticky="ew", padx=14, pady=4)
        self.estimatemidivar = tk.StringVar(value="some")

        self.estimatemidiA = ctk.CTkRadioButton(self.midiframe, text=self.L("estmidiA"), value="default", variable=self.estimatemidivar, font=self.font)
        self.estimatemidiA.grid(row=0, column=0, sticky="w", padx=12, pady=6)
        CTkToolTip(self.estimatemidiA, message=self.L("estmidiA2"), font=self.font)

        self.estimatemidiB = ctk.CTkRadioButton(self.midiframe, text=self.L("estmidiB"), value="some", variable=self.estimatemidivar, font=self.font)
        self.estimatemidiB.grid(row=1, column=0, sticky="w", padx=12, pady=6)
        CTkToolTip(self.estimatemidiB, message=self.L("estmidiB2"), font=self.font)

        self.estimatemidiC = ctk.CTkRadioButton(self.midiframe, text=self.L("estmidiC"), value="off", variable=self.estimatemidivar, font=self.font)
        self.estimatemidiC.grid(row=2, column=0, sticky="w", padx=12, pady=6)

        global estimate_midi
        estimate_midi = self.estimatemidivar

        self.detectbreathvar = tk.BooleanVar(value=False)
        self.detectbreath = ctk.CTkCheckBox(right2, text=self.L("detbre"), variable=self.detectbreathvar, font=self.font)
        self.detectbreath.grid(row=2, column=0, padx=14, pady=8, sticky="w")
        CTkToolTip(self.detectbreath, message=self.L("detbre2"), font=self.font)
        global detectbreath
        detectbreath = self.detectbreathvar

        self.raw_path_lbl = ctk.CTkLabel(
            right2,
            text="โฟลเดอร์ข้อมูลดิบที่เลือก: (ยังไม่ได้เลือก — กรุณากดปุ่มด้านล่าง)",
            font=self.font,
            text_color="#CBD5E1",
            wraplength=560,
            justify="left",
        )
        self.raw_path_lbl.grid(row=3, column=0, padx=14, pady=4, sticky="w")

        btn_row2 = ctk.CTkFrame(right2, fg_color="transparent")
        btn_row2.grid(row=4, column=0, sticky="ew", padx=10, pady=8)
        btn_row2.grid_columnconfigure((0, 1), weight=1)

        btn_raw = ctk.CTkButton(btn_row2, text="📂 1. " + self.L("rawdata"), command=self.grab_raw_data, font=self.font_bold, height=40)
        btn_raw.grid(row=0, column=0, padx=6, pady=6, sticky="ew")
        CTkToolTip(btn_raw, message=self.L("rawdata2"), font=self.font)

        btn_prep = ctk.CTkButton(
            btn_row2,
            text="🚀 2. " + self.L("prepdata"),
            command=self.run_segment_async,
            font=self.font_bold,
            height=40,
            fg_color="#059669",
            hover_color="#10B981",
        )
        btn_prep.grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        CTkToolTip(btn_prep, message=self.L("prepdata2"), font=self.font)

    def autofill_tab2_defaults(self):
        vram = hw_info.get("vram_gb", 0)
        rec_seg = 4.0 if (vram > 0 and vram < 6) else 6.0
        self.maxsil_str.set("2")
        self.maxsil_slider.set(2)
        self.maxseg_str.set(str(rec_seg))
        self.maxseg_slider.set(rec_seg)
        self.estimatemidivar.set("some")
        self.detectbreathvar.set(False)
        self.auto_backup_var.set(True)
        self.notify_status(
            f"กรอกค่าแนะนำสำหรับแท็บที่ 2 สำเร็จ! (ความเงียบสูงสุด = 2, ความยาวเซกเมนต์ = {rec_seg} วินาที, ประเมิน MIDI = SOME)",
            level="success",
        )

    # ==========================================================================
    # TAB 3: การตั้งค่าโมเดล (Model Configuration & Langloader)
    # ==========================================================================
    def _build_tab3_configuration(self):
        t3 = self.tab(self.tab3_name)
        t3.grid_columnconfigure((0, 1), weight=1)

        # Top Guide Banner
        guide3 = ctk.CTkFrame(t3)
        guide3.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(8, 4))
        guide3.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            guide3,
            text=(
                "💡 คำแนะนำขั้นตอนที่ 3 (การตั้งค่าโมเดล): เลือกประเภทโมเดล (Acoustic หรือ Variance) -> เลือกโฟลเดอร์ข้อมูล -> เลือกโฟลเดอร์ Checkpoint -> เลือกชุด Preset\n"
                "📌 ตัวอย่างการกรอก: Preset = '4. BRE/ENE + Pitch' | ภาษา = 'th' หรือ 'other' | ID = '0' | ความถี่การบันทึก = '2000' | กดปุ่ม 'คำนวณค่าตามฮาร์ดแวร์'"
            ),
            font=self.font,
            text_color="#38BDF8",
            justify="left",
        ).grid(row=0, column=0, padx=14, pady=6, sticky="w")

        btn_autotune3 = ctk.CTkButton(
            guide3,
            text="⚡ คำนวณ Batch Size & ค่าแนะนำตามฮาร์ดแวร์",
            command=self.autotune_tab3_for_hardware,
            font=self.font_bold,
            width=290,
        )
        btn_autotune3.grid(row=0, column=1, padx=14, pady=6)

        # Row 1: Type, Custom Config Switch, Data Folder, Checkpoint Folder
        self.frame5 = ctk.CTkFrame(t3)
        self.frame5.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=4)
        self.frame5.grid_columnconfigure((2, 3, 4), weight=1)

        ctk.CTkLabel(self.frame5, text=self.L("type"), font=self.font_bold).grid(row=0, column=0, rowspan=2, padx=14, pady=6)
        self.trtype = tk.IntVar(value=1)
        self.acobutton = ctk.CTkRadioButton(self.frame5, text=self.L("aco"), variable=self.trtype, value=1, command=self._on_model_type_change, font=self.font_bold)
        self.acobutton.grid(row=0, column=1, padx=8, pady=4, sticky="w")
        self.varbutton = ctk.CTkRadioButton(self.frame5, text=self.L("var"), variable=self.trtype, value=2, command=self._on_model_type_change, font=self.font_bold)
        self.varbutton.grid(row=1, column=1, padx=8, pady=4, sticky="w")
        global trainselect
        trainselect = self.trtype

        global adv_on
        adv_on = tk.StringVar(value="off")
        self.advswitch = ctk.CTkSwitch(
            self.frame5,
            text=self.L("adv"),
            variable=adv_on,
            onvalue="on",
            offvalue="off",
            command=self.changeState,
            font=self.font,
        )
        self.advswitch.grid(row=0, column=2, padx=10, pady=4, sticky="w")
        CTkToolTip(self.advswitch, message=self.L("adv2"), font=self.font)

        global config_name
        config_name = tk.StringVar(value="custom_thai_singer")
        self.confnamebox = ctk.CTkEntry(self.frame5, textvariable=config_name, state=tk.DISABLED, font=self.font, width=220)
        self.confnamebox.grid(row=1, column=2, padx=10, pady=4, sticky="ew")

        self.databutton = ctk.CTkButton(self.frame5, text="📂 " + self.L("datafolder"), command=self.grab_data_folder, font=self.font_bold, height=38)
        self.databutton.grid(row=0, column=3, rowspan=2, padx=8, pady=6, sticky="ew")
        CTkToolTip(self.databutton, message=self.L("datafolder2"), font=self.font)

        self.ckptbutton = ctk.CTkButton(self.frame5, text="💾 " + self.L("savefolder"), command=self.ckpt_folder_save, font=self.font_bold, height=38)
        self.ckptbutton.grid(row=0, column=4, rowspan=2, padx=(8, 14), pady=6, sticky="ew")
        CTkToolTip(self.ckptbutton, message=self.L("savefolder2"), font=self.font)

        # Row 2: Left (Presets & Checkboxes) and Right (Speakers & Langloader)
        self.frame6 = ctk.CTkFrame(t3)
        self.frame6.grid(row=2, column=0, sticky="nsew", padx=(16, 8), pady=4)
        self.frame6.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.frame6, text=self.L("confsel"), font=self.font_bold).grid(row=0, column=0, padx=14, pady=8, sticky="w")
        global preset
        preset = ctk.StringVar(value="4. BRE/ENE + Pitch")
        self.configbox = ctk.CTkComboBox(
            self.frame6,
            values=[
                "1. Basic functions",
                "2. Pitch",
                "3. Breathiness/Energy",
                "4. BRE/ENE + Pitch",
                "5. Tension",
                "6. Tension + Pitch",
                "7. Kitchen Sink",
            ],
            variable=preset,
            command=self.combobox_callback,
            state="readonly",
            font=self.font,
            dropdown_font=self.font,
            width=260,
        )
        self.configbox.grid(row=0, column=1, padx=12, pady=8, sticky="ew")

        ctk.CTkLabel(self.frame6, text=self.L("advconfig"), font=self.font_bold).grid(row=1, column=0, columnspan=2, padx=14, pady=(2, 4), sticky="w")
        self.subframe = ctk.CTkFrame(self.frame6)
        self.subframe.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=4)
        self.subframe.grid_columnconfigure((1, 2, 3), weight=1)

        global randaug, trainpitch, trainbre, trainten, trainvoc, traindur, stretchaug, trainene, preferds, vr, wavenet
        randaug = tk.BooleanVar(value=True)
        trainpitch = tk.BooleanVar(value=True)
        trainbre = tk.BooleanVar(value=True)
        trainten = tk.BooleanVar(value=False)
        trainvoc = tk.BooleanVar(value=False)
        traindur = tk.BooleanVar(value=True)
        stretchaug = tk.BooleanVar(value=True)
        trainene = tk.BooleanVar(value=True)
        preferds = tk.BooleanVar(value=False)
        vr = tk.BooleanVar(value=False)
        wavenet = tk.BooleanVar(value=False)

        self.confbox6 = ctk.CTkCheckBox(self.subframe, text="dur (ความยาว)", variable=traindur, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox6.grid(row=2, column=1, pady=5, padx=8, sticky="w")
        self.confbox1 = ctk.CTkCheckBox(self.subframe, text="gen (คีย์/เพศเสียง)", variable=randaug, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox1.grid(row=2, column=2, pady=5, padx=8, sticky="w")
        self.confbox7 = ctk.CTkCheckBox(self.subframe, text="vel (ความเร็ว)", variable=stretchaug, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox7.grid(row=2, column=3, pady=5, padx=8, sticky="w")

        self.confbox4 = ctk.CTkCheckBox(self.subframe, text="ten (ความตึงเสียง)", variable=trainten, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox4.grid(row=3, column=1, pady=5, padx=8, sticky="w")
        self.confbox5 = ctk.CTkCheckBox(self.subframe, text="voc (ความก้อง)", variable=trainvoc, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox5.grid(row=3, column=2, pady=5, padx=8, sticky="w")
        self.confbox2 = ctk.CTkCheckBox(self.subframe, text="pit (ระดับเสียง)", variable=trainpitch, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox2.grid(row=3, column=3, pady=5, padx=8, sticky="w")

        self.confbox3 = ctk.CTkCheckBox(self.subframe, text="bre (ลมหายใจ)", variable=trainbre, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox3.grid(row=4, column=1, pady=5, padx=8, sticky="w")
        self.confbox8 = ctk.CTkCheckBox(self.subframe, text="ene (พลังงาน)", variable=trainene, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox8.grid(row=4, column=2, pady=5, padx=8, sticky="w")
        self.confbox12 = ctk.CTkCheckBox(self.subframe, text="dummy", state=tk.DISABLED, font=self.font)
        self.confbox12.grid(row=4, column=3, pady=5, padx=8, sticky="w")

        self.confbox9 = ctk.CTkCheckBox(self.subframe, text="prefer_ds", variable=preferds, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox9.grid(row=5, column=1, pady=6, padx=8, sticky="w")
        self.confbox11 = ctk.CTkCheckBox(self.subframe, text=self.L("wavenet"), variable=wavenet, onvalue=True, offvalue=False, state=tk.DISABLED, font=self.font)
        self.confbox11.grid(row=5, column=2, columnspan=2, pady=6, padx=8, sticky="w")

        self.confbox10 = ctk.CTkCheckBox(self.frame6, text=self.L("vr"), variable=vr, onvalue=True, offvalue=False, font=self.font)
        self.confbox10.grid(row=3, column=0, columnspan=2, padx=14, pady=8, sticky="w")

        # Speakers Frame (Right)
        self.frame14 = ctk.CTkFrame(t3)
        self.frame14.grid(row=2, column=1, sticky="nsew", padx=(8, 16), pady=4)
        self.frame14.grid_columnconfigure((0, 1, 2), weight=1)
        self.frame14.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(self.frame14, text=self.L("speaker"), font=self.font_bold).grid(row=0, column=0, padx=12, pady=6)
        ctk.CTkLabel(self.frame14, text=self.L("spk_lang"), font=self.font_bold).grid(row=0, column=1, padx=12, pady=6)
        ctk.CTkLabel(self.frame14, text=self.L("spk_id"), font=self.font_bold).grid(row=0, column=2, padx=12, pady=6)

        self.subframe2 = ctk.CTkScrollableFrame(self.frame14, height=150)
        self.subframe2.grid(row=1, column=0, columnspan=3, sticky="nsew", padx=10, pady=4)
        self.subframe2.grid_columnconfigure(0, weight=1)

        self.langedit = ctk.CTkButton(self.frame14, text="📖 " + self.L("lang_edit"), command=self.langeditor, font=self.font_bold, height=36)
        self.langedit.grid(row=2, column=0, columnspan=3, padx=12, pady=8, sticky="ew")

        # Row 3: Save Interval, Max Batch Size, Save Configuration Button
        bottom3 = ctk.CTkFrame(t3)
        bottom3.grid(row=3, column=0, columnspan=2, sticky="ew", padx=16, pady=(4, 10))
        bottom3.grid_columnconfigure((0, 1, 2), weight=1)

        # Save Interval
        self.frame7 = ctk.CTkFrame(bottom3)
        self.frame7.grid(row=0, column=0, sticky="ew", padx=8, pady=6)
        self.frame7.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.frame7, text=self.L("saveint") + " (แนะนำ: 2000)", font=self.font_bold).grid(row=0, column=0, columnspan=2, padx=10, pady=4, sticky="w")
        global save_int
        save_int = tk.IntVar(value=2000)
        self.saveint_str = tk.StringVar(value="2000")
        self.saveintslider = ctk.CTkSlider(
            self.frame7,
            from_=500,
            to=10000,
            number_of_steps=19,
            command=lambda v: self.saveint_str.set(str(int(round(v)))),
        )
        self.saveintslider.set(2000)
        self.saveintslider.grid(row=1, column=0, padx=10, pady=6, sticky="ew")
        self.saveintbox = ctk.CTkEntry(self.frame7, textvariable=self.saveint_str, width=85, font=self.font_bold)
        self.saveintbox.grid(row=1, column=1, padx=10, pady=6)

        # Max Batch Size
        self.frame8 = ctk.CTkFrame(bottom3)
        self.frame8.grid(row=0, column=1, sticky="ew", padx=8, pady=6)
        self.frame8.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.frame8, text=self.L("maxbatch") + f" (แนะนำสำหรับเครื่องนี้: {hw_info['recommended_batch_acoustic']})", font=self.font_bold).grid(row=0, column=0, columnspan=2, padx=10, pady=4, sticky="w")
        global batch_size
        batch_size = tk.IntVar(value=hw_info["recommended_batch_acoustic"])
        self.batch_str = tk.StringVar(value=str(hw_info["recommended_batch_acoustic"]))
        self.batchslider = ctk.CTkSlider(
            self.frame8,
            from_=1,
            to=64,
            number_of_steps=63,
            command=lambda v: self.batch_str.set(str(int(round(v)))),
        )
        self.batchslider.set(hw_info["recommended_batch_acoustic"])
        self.batchslider.grid(row=1, column=0, padx=10, pady=6, sticky="ew")
        self.batchbox = ctk.CTkEntry(self.frame8, textvariable=self.batch_str, width=85, font=self.font_bold)
        self.batchbox.grid(row=1, column=1, padx=10, pady=6)

        # Save Button
        btn_save_cfg = ctk.CTkButton(
            bottom3,
            text="💾 " + self.L("saveconf"),
            command=self.write_config,
            font=self.font_bold,
            height=54,
            fg_color="#059669",
            hover_color="#10B981",
        )
        btn_save_cfg.grid(row=0, column=2, sticky="ew", padx=12, pady=6)

    def _on_model_type_change(self):
        t_val = self.trtype.get()
        rec_b = hw_info["recommended_batch_acoustic"] if t_val == 1 else hw_info["recommended_batch_variance"]
        self.batch_str.set(str(rec_b))
        self.batchslider.set(rec_b)
        m_name = "โมเดลเนื้อเสียง (Acoustic)" if t_val == 1 else "โมเดลความแปรปรวน (Variance)"
        self.notify_status(f"เลือกประเภท: {m_name} — ปรับขนาด Max Batch Size แนะนำเป็น {rec_b} อัตโนมัติ", level="info")

    def autotune_tab3_for_hardware(self):
        t_val = self.trtype.get() or 1
        self.trtype.set(t_val)
        rec_b = hw_info["recommended_batch_acoustic"] if t_val == 1 else hw_info["recommended_batch_variance"]
        self.batch_str.set(str(rec_b))
        self.batchslider.set(rec_b)
        self.saveint_str.set("2000")
        self.saveintslider.set(2000)
        preset.set("4. BRE/ENE + Pitch")
        self.combobox_callback("4. BRE/ENE + Pitch")
        self.notify_status(
            f"ปรับจูนพารามิเตอร์ตามฮาร์ดแวร์สำเร็จ! (Preset 4 | Max Batch Size = {rec_b} | Save Interval = 2000)",
            level="success",
        )

    # ==========================================================================
    # TAB 4: ประมวลผลและฝึกสอน (Preprocess / Binarize & Train)
    # ==========================================================================
    def _build_tab4_preprocess_and_train(self):
        t4 = self.tab(self.tab4_name)
        t4.grid_columnconfigure((0, 1), weight=1)

        guide4 = ctk.CTkFrame(t4)
        guide4.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(10, 6))
        ctk.CTkLabel(
            guide4,
            text=(
                "💡 คำแนะนำขั้นตอนที่ 4 (ประมวลผลและฝึกสอน): กดปุ่มเรียงตามลำดับ 1 -> 2 -> 3a (ทำครั้งเดียวต่อชุดข้อมูล) -> 3b (เริ่มฝึกสอน)\n"
                "📌 ระบบจะแสดงความคืบหน้าและแจ้งเตือนภาษาไทยแบบสดในคอนโซลด้านล่างตลอดเวลา และสามารถกดหยุดหรือฝึกสอนต่อ (Resume) ได้ทันที"
            ),
            font=self.font,
            text_color="#38BDF8",
            justify="left",
        ).grid(row=0, column=0, padx=14, pady=8, sticky="w")

        self.frame9 = ctk.CTkFrame(t4)
        self.frame9.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=6)
        self.frame9.grid_columnconfigure((0, 1, 2), weight=1)

        self.loadbutton = ctk.CTkButton(self.frame9, text="1. " + self.L("step1"), command=self.load_config_function, font=self.font_bold, height=46)
        self.loadbutton.grid(row=0, column=0, padx=12, pady=12, sticky="ew")
        CTkToolTip(self.loadbutton, message=self.L("step1-2"), font=self.font)

        self.savebutton = ctk.CTkButton(self.frame9, text="2. " + self.L("step2"), command=self.ckpt_folder_save, font=self.font_bold, height=46)
        self.savebutton.grid(row=0, column=1, padx=12, pady=12, sticky="ew")
        CTkToolTip(self.savebutton, message=self.L("step2-2"), font=self.font)

        self.tensorpatch = ctk.CTkButton(self.frame9, text="⚡ " + self.L("patchbutton"), command=self.tensor_patch, font=self.font_bold, height=46)
        self.tensorpatch.grid(row=0, column=2, padx=12, pady=12, sticky="ew")
        CTkToolTip(self.tensorpatch, message=self.L("patchtip"), font=self.font)

        self.binarizebutton = ctk.CTkButton(
            self.frame9,
            text="3a. " + self.L("step3a"),
            command=self.binarize_async,
            font=self.font_bold,
            height=48,
            fg_color="#0284C7",
            hover_color="#0369A1",
        )
        self.binarizebutton.grid(row=1, column=0, padx=12, pady=12, sticky="ew")
        CTkToolTip(self.binarizebutton, message=self.L("step3a2"), font=self.font)

        self.trainbutton = ctk.CTkButton(
            self.frame9,
            text="3b. " + self.L("step3b"),
            command=lambda: self.train_function_async(reset=True),
            font=self.font_bold,
            height=48,
            fg_color="#059669",
            hover_color="#10B981",
        )
        self.trainbutton.grid(row=1, column=1, padx=12, pady=12, sticky="ew")

        self.resume_train_btn = ctk.CTkButton(
            self.frame9,
            text="3c. ฝึกสอนต่อจาก Checkpoint ล่าสุด (Resume Training)",
            command=lambda: self.train_function_async(reset=False),
            font=self.font_bold,
            height=48,
            fg_color="#7C3AED",
            hover_color="#6D28D9",
        )
        self.resume_train_btn.grid(row=1, column=2, padx=12, pady=12, sticky="ew")

        self.train_selection_lbl = ctk.CTkLabel(
            self.frame9,
            text="ไฟล์ Config ที่เลือก: [ยังไม่ได้เลือก] | โฟลเดอร์ Checkpoint: [ยังไม่ได้เลือก]",
            font=self.font,
            text_color="#CBD5E1",
        )
        self.train_selection_lbl.grid(row=2, column=0, columnspan=3, padx=14, pady=(2, 10), sticky="w")

        # Bottom Info & Stop / TensorBoard Controls
        self.frame10 = ctk.CTkFrame(t4)
        self.frame10.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=6)
        self.frame10.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(self.frame10, text="✅ " + self.L("warning1"), font=self.font_bold, text_color="#10B981").grid(row=0, column=0, padx=14, pady=(8, 2), sticky="w")
        ctk.CTkLabel(self.frame10, text="ℹ️ " + self.L("warning2"), font=self.font, text_color="#CBD5E1").grid(row=1, column=0, padx=14, pady=(0, 8), sticky="w")

        btn_stop = ctk.CTkButton(
            self.frame10,
            text="⏹ หยุดการฝึกสอน / หยุดโปรเซสทันที (Stop Process)",
            command=self.stop_active_process,
            font=self.font_bold,
            fg_color="#DC2626",
            hover_color="#EF4444",
            width=300,
            height=40,
        )
        btn_stop.grid(row=0, column=1, rowspan=2, padx=14, pady=8)

    # ==========================================================================
    # TAB 5: ส่งออกนักร้อง พื้นฐาน (Basic Export ONNX & OpenUtau Package)
    # ==========================================================================
    def _build_tab5_export_basic(self):
        t5 = self.tab(self.tab5_name)
        t5.grid_columnconfigure(0, weight=1)

        guide5 = ctk.CTkFrame(t5)
        guide5.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 6))
        ctk.CTkLabel(
            guide5,
            text=(
                "💡 คำแนะนำขั้นตอนที่ 5 (ส่งออกนักร้องพื้นฐาน): แปลง Checkpoint ทั้ง Acoustic และ Variance เป็นไฟล์ ONNX ในส่วนบน "
                "จากนั้นระบุชื่อนักร้อง (เช่น DELTA_ThaiSinger_V1) ในส่วนล่างเพื่อสร้างโฟลเดอร์นักร้องสำหรับ OpenUtau"
            ),
            font=self.font,
            text_color="#38BDF8",
            justify="left",
        ).grid(row=0, column=0, padx=14, pady=8, sticky="w")

        self.frame12 = ctk.CTkFrame(t5)
        self.frame12.grid(row=1, column=0, sticky="ew", padx=16, pady=6)
        self.frame12.grid_columnconfigure((1, 2), weight=1)

        self.expselect_option = tk.IntVar(value=1)
        ctk.CTkRadioButton(self.frame12, text=self.L("aco"), variable=self.expselect_option, value=1, font=self.font_bold).grid(row=0, column=0, padx=16, pady=6, sticky="w")
        ctk.CTkRadioButton(self.frame12, text=self.L("var"), variable=self.expselect_option, value=2, font=self.font_bold).grid(row=1, column=0, padx=16, pady=6, sticky="w")
        global expselect
        expselect = self.expselect_option

        btn_sel_ckpt5 = ctk.CTkButton(self.frame12, text="📂 1. " + self.L("step2"), command=self.ckpt_folder_save, font=self.font_bold, height=42)
        btn_sel_ckpt5.grid(row=0, column=1, rowspan=2, padx=12, pady=10, sticky="ew")

        global onnx_folder
        onnx_folder = self.onnx_folder_save

        btn_onnx5 = ctk.CTkButton(
            self.frame12,
            text="⚙️ 2. " + self.L("onnx"),
            command=self.run_onnx_export_async,
            font=self.font_bold,
            height=42,
            fg_color="#0284C7",
            hover_color="#0369A1",
        )
        btn_onnx5.grid(row=0, column=2, rowspan=2, padx=12, pady=10, sticky="ew")

        self.frame13 = ctk.CTkFrame(t5)
        self.frame13.grid(row=2, column=0, sticky="ew", padx=16, pady=8)
        self.frame13.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(self.frame13, text="📂 " + self.L("getaco"), command=self.get_aco_folder, font=self.font_bold, height=40).grid(row=0, column=0, padx=12, pady=8, sticky="ew")
        ctk.CTkButton(self.frame13, text="📂 " + self.L("getvar"), command=self.get_var_folder, font=self.font_bold, height=40).grid(row=0, column=1, padx=12, pady=8, sticky="ew")

        global ou_name_var
        ou_name_var = tk.StringVar(value="DELTA_ThaiSinger_V1")
        self.namebox = ctk.CTkEntry(self.frame13, textvariable=ou_name_var, font=self.font_bold, height=38)
        self.namebox.grid(row=1, column=0, padx=12, pady=8, sticky="ew")
        CTkToolTip(self.namebox, message=self.L("namebox"), font=self.font)

        ctk.CTkButton(self.frame13, text="📁 " + self.L("ousave"), command=self.get_OU_folder, font=self.font_bold, height=38).grid(row=1, column=1, padx=12, pady=8, sticky="ew")
        ctk.CTkButton(self.frame13, text="🎵 " + self.L("vocoder"), command=self.get_vocoder, font=self.font, height=40).grid(row=2, column=0, padx=12, pady=8, sticky="ew")
        ctk.CTkButton(
            self.frame13,
            text="🚀 " + self.L("ouexport"),
            command=self.run_OU_config,
            font=self.font_bold,
            height=42,
            fg_color="#059669",
            hover_color="#10B981",
        ).grid(row=2, column=1, padx=12, pady=8, sticky="ew")

    # ==========================================================================
    # TAB 6: ส่งออกนักร้อง ขั้นสูง (Advanced Export ONNX & OpenUtau Package)
    # ==========================================================================
    def _build_tab6_export_advanced(self):
        t6 = self.tab(self.tab6_name)
        t6.grid_columnconfigure(0, weight=1)

        self.frame15 = ctk.CTkFrame(t6)
        self.frame15.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        self.frame15.grid_columnconfigure((1, 2), weight=1)

        self.expselect_option2 = tk.IntVar(value=1)
        ctk.CTkRadioButton(self.frame15, text=self.L("aco"), variable=self.expselect_option2, value=1, font=self.font_bold).grid(row=0, column=0, padx=16, pady=6, sticky="w")
        ctk.CTkRadioButton(self.frame15, text=self.L("var"), variable=self.expselect_option2, value=2, font=self.font_bold).grid(row=1, column=0, padx=16, pady=6, sticky="w")
        global expselect2
        expselect2 = self.expselect_option2

        ctk.CTkButton(self.frame15, text="📂 1. " + self.L("step2"), command=self.ckpt_folder_save, font=self.font_bold, height=42).grid(row=0, column=1, rowspan=2, padx=12, pady=10, sticky="ew")
        ctk.CTkButton(
            self.frame15,
            text="⚙️ 2. " + self.L("onnx"),
            command=self.run_onnx_export2_async,
            font=self.font_bold,
            height=42,
            fg_color="#0284C7",
            hover_color="#0369A1",
        ).grid(row=0, column=2, rowspan=2, padx=12, pady=10, sticky="ew")

        self.frame16 = ctk.CTkFrame(t6)
        self.frame16.grid(row=1, column=0, sticky="ew", padx=16, pady=8)
        self.frame16.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(self.frame16, text="📂 " + self.L("aco"), command=self.get_aco_folder, font=self.font_bold, height=38).grid(row=0, column=0, padx=10, pady=8, sticky="ew")
        ctk.CTkButton(self.frame16, text="📂 " + self.L("dur"), command=self.get_dur_folder, font=self.font_bold, height=38).grid(row=0, column=1, padx=10, pady=8, sticky="ew")
        ctk.CTkButton(self.frame16, text="📂 " + self.L("var"), command=self.get_var_folder, font=self.font_bold, height=38).grid(row=0, column=2, padx=10, pady=8, sticky="ew")

        ctk.CTkButton(self.frame16, text="📂 " + self.L("pit"), command=self.get_pitch_folder, font=self.font_bold, height=38).grid(row=1, column=0, padx=10, pady=8, sticky="ew")
        ctk.CTkButton(self.frame16, text="🎵 " + self.L("vocoder_adv"), command=self.get_vocoder, font=self.font, height=38).grid(row=1, column=1, padx=10, pady=8, sticky="ew")
        ctk.CTkButton(self.frame16, text="📁 " + self.L("ousave"), command=self.get_OU_folder, font=self.font_bold, height=38).grid(row=1, column=2, padx=10, pady=8, sticky="ew")

        global ou_name_var2
        ou_name_var2 = tk.StringVar(value="DELTA_ThaiSinger_Adv_V1")
        self.namebox2 = ctk.CTkEntry(self.frame16, textvariable=ou_name_var2, font=self.font_bold, height=40)
        self.namebox2.grid(row=2, column=0, columnspan=2, padx=10, pady=8, sticky="ew")

        ctk.CTkButton(
            self.frame16,
            text="🚀 " + self.L("ouexport"),
            command=self.run_adv_config,
            font=self.font_bold,
            height=40,
            fg_color="#059669",
            hover_color="#10B981",
        ).grid(row=2, column=2, padx=10, pady=8, sticky="ew")

    # ==========================================================================
    # TAB 7: คู่มือสอนใช้งาน & ตัวอย่างการกรอกข้อมูล (Interactive Thai Guide)
    # ==========================================================================
    def _build_tab7_thai_tutorial_and_examples(self):
        t7 = self.tab(self.tab7_name)
        t7.grid_columnconfigure((0, 1), weight=1)
        t7.grid_rowconfigure(0, weight=1)

        # Left: Step-by-Step Manual
        left_manual = ctk.CTkFrame(t7)
        left_manual.grid(row=0, column=0, sticky="nsew", padx=(14, 8), pady=10)
        left_manual.grid_columnconfigure(0, weight=1)
        left_manual.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            left_manual,
            text="📘 คู่มือสอนวิธีใช้งาน DELTA SYNTH DiffSinger ทีละขั้นตอน (ตั้งแต่เริ่มต้นจนใช้งานจริง)",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        manual_box = ctk.CTkTextbox(left_manual, font=self.font, wrap="word")
        manual_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        full_manual_lines = []
        for item in ThaiTutorialGuide.STEP_BY_STEP_GUIDE:
            full_manual_lines.append(f"【{item['step']}】")
            full_manual_lines.append(f"สรุป: {item['summary']}")
            full_manual_lines.append(item["details"])
            full_manual_lines.append("-" * 68)
        manual_box.insert("1.0", "\n".join(full_manual_lines))
        manual_box.configure(state="disabled")

        # Right: Concrete Input Examples & Error Diagnostic Guide
        right_ex = ctk.CTkFrame(t7)
        right_ex.grid(row=0, column=1, sticky="nsew", padx=(8, 14), pady=10)
        right_ex.grid_columnconfigure(0, weight=1)
        right_ex.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            right_ex,
            text="📝 ตารางสอนตัวอย่างการกรอกข้อมูลตามแต่ละช่อง & วิธีแก้ปัญหาที่พบบ่อย",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        ex_box = ctk.CTkTextbox(right_ex, font=self.font, wrap="word")
        ex_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        ex_lines = ["=== ตัวอย่างการกรอกข้อมูลที่ถูกต้องในแต่ละช่อง ==="]
        for field_name, sample_val, explanation in ThaiTutorialGuide.FIELD_EXAMPLES_TABLE:
            ex_lines.append(f"• {field_name}")
            ex_lines.append(f"  👉 ตัวอย่างที่ควรกรอก: {sample_val}")
            ex_lines.append(f"  💡 คำอธิบาย: {explanation}\n")

        ex_lines.append("\n=== ฐานข้อมูลข้อผิดพลาด สาเหตุ และวิธีแก้ไขปัญหาอัตโนมัติ ===")
        for idx, pat in enumerate(ThaiErrorDiagnostics.ERROR_PATTERNS, start=1):
            ex_lines.append(f"{idx}. {pat['title']}")
            ex_lines.append(f"   - สาเหตุ: {pat['cause']}")
            ex_lines.append(f"   - วิธีแก้ไข:\n{pat['solution']}\n")

        ex_box.insert("1.0", "\n".join(ex_lines))
        ex_box.configure(state="disabled")

    # ==========================================================================
    # Core Methods & Workflows (Upgraded & Bug-Fixed In-Place)
    # ==========================================================================
    def changeState(self):
        state_val = tk.NORMAL if adv_on.get() == "on" else tk.DISABLED
        for chk in [
            self.confbox1,
            self.confbox2,
            self.confbox3,
            self.confbox4,
            self.confbox5,
            self.confbox6,
            self.confbox7,
            self.confbox8,
            self.confbox9,
            self.confbox11,
            self.confnamebox,
        ]:
            chk.configure(state=state_val)
        self.notify_status(f"สถานะโหมดตั้งค่าขั้นสูง (Custom Config): {adv_on.get().upper()}", level="info")

    def combobox_callback(self, choice):
        preset_map = {
            "1. Basic functions": (True, False, False, False, False, True, True, False),
            "2. Pitch": (True, True, False, False, False, True, True, False),
            "3. Breathiness/Energy": (True, False, True, False, False, True, True, True),
            "4. BRE/ENE + Pitch": (True, True, True, False, False, True, True, True),
            "5. Tension": (True, False, False, True, False, True, True, False),
            "6. Tension + Pitch": (True, True, False, True, False, True, True, False),
            "7. Kitchen Sink": (True, True, True, True, True, True, True, True),
        }
        if choice in preset_map:
            c1, c2, c3, c4, c5, c6, c7, c8 = preset_map[choice]
            for box, val in zip(
                [self.confbox1, self.confbox2, self.confbox3, self.confbox4, self.confbox5, self.confbox6, self.confbox7, self.confbox8],
                [c1, c2, c3, c4, c5, c6, c7, c8],
            ):
                if val:
                    box.select()
                else:
                    box.deselect()
            self.notify_status(f"เลือกชุดการตั้งค่าสำเร็จรูป: '{choice}' เรียบร้อยแล้ว", level="info")

    def refresh(self, choice, master):
        """เปลี่ยนภาษาของหน้าต่างโปรแกรมทันที (แก้ไขบั๊ก create_widgets ที่ขาดวงเล็บในโค้ดเดิม)"""
        guisettings["lang"] = choice
        self.save_gui_settings()
        self.L.load_lang(choice)
        self.log_console(f"[เปลี่ยนภาษา] ตั้งค่าภาษาที่แสดงผลเป็น {choice}")
        if self.app_ref:
            self.destroy()
            self.app_ref.rebuild_tabs()

    def credit(self, url):
        webbrowser.open_new(url)

    @staticmethod
    def is_hidden_folder(folder):
        return folder.startswith(".")

    def dl_update_async(self):
        if self.is_running_task:
            messagebox.showinfo("กำลังทำงาน", "มีกระบวนการกำลังทำงานอยู่ กรุณารอให้เสร็จสิ้นก่อน")
            return
        threading.Thread(target=self.dl_update, daemon=True).start()

    def dl_update(self):
        """ดาวน์โหลดและอัปเดตเครื่องมือ DiffSinger, SOME, nnsvs-db-converter, RMVPE และ Vocoders พร้อมแพตช์ฮาร์ดแวร์"""
        self.is_running_task = True
        try:
            os.chdir(main_path)
            path_mgr.ensure_all_directories()
            self.notify_status("กำลังเตรียมดาวน์โหลดและอัปเดตเครื่องมือหลักของ DiffSinger...", level="running", progress=0.05)

            downloads = [
                ("nnsvs-db-converter", "https://github.com/UtaUtaUtau/nnsvs-db-converter/archive/refs/heads/main.zip", "main_uta.zip", ".", "nnsvs-db-converter-main", "nnsvs-db-converter"),
                ("DiffSinger", "https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger/archive/refs/heads/main.zip", "version2-backport.zip", ".", "Thai-Fix-DiffSinger-main", "DiffSinger"),
                ("PC-NSF-HiFiGAN", "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip", "pc_vocoder.zip", "DiffSinger/checkpoints", None, None),
                ("NSF-HiFiGAN", "https://github.com/openvpi/vocoders/releases/download/nsf-hifigan-44.1k-hop512-128bin-2024.02/nsf_hifigan_44.1k_hop512_128bin_2024.02.zip", "old_vocoder.zip", "DiffSinger/checkpoints", None, None),
                ("RMVPE Pitch Model", "https://github.com/yxlllc/RMVPE/releases/download/230917/rmvpe.zip", "rmvpe.zip", "DiffSinger/checkpoints/rmvpe", None, None),
                ("HNSEP Vocal Remover", "https://github.com/yxlllc/vocal-remover/releases/download/hnsep_240512/hnsep_240512.zip", "hnsep.zip", "DiffSinger/checkpoints", None, None),
                ("SOME Pitch Checkpoint", "https://github.com/openvpi/SOME/releases/download/v1.0.0-baseline/0119_continuous128_5spk.zip", "some_ckpt.zip", "DiffSinger/checkpoints/SOME", None, None),
                ("SOME Scripts", "https://github.com/agentasteriski/SOME-lite/archive/refs/heads/main.zip", "some_scripts.zip", ".", "SOME-lite-main", "SOME"),
                ("Dictionaries", "https://github.com/agentasteriski/difftrainer-dictfiles/archive/refs/heads/main.zip", "dicts.zip", "DiffSinger/dictionaries", None, None),
            ]

            import requests
            total_items = len(downloads)
            for idx, (label, url, zip_name, extract_to, src_folder, dst_folder) in enumerate(downloads, start=1):
                prog = round(idx / (total_items + 1), 2)
                self.notify_status(f"[{idx}/{total_items}] กำลังดาวน์โหลด {label}...", level="running", progress=prog)
                self.log_console(f"⬇ กำลังดาวน์โหลด {label} จาก {url}")
                resp = requests.get(url, stream=True, timeout=60)
                resp.raise_for_status()
                with open(zip_name, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                os.makedirs(extract_to, exist_ok=True)
                with zipfile.ZipFile(zip_name, "r") as zf:
                    zf.extractall(extract_to)
                os.remove(zip_name)
                if src_folder and dst_folder and os.path.exists(src_folder):
                    if os.path.exists(dst_folder):
                        shutil.rmtree(dst_folder, ignore_errors=True)
                    os.rename(src_folder, dst_folder)

            # Move dictionary files if nested
            dicts_subsubfolder = os.path.join("DiffSinger", "dictionaries", "difftrainer-dictfiles-main")
            if os.path.exists(dicts_subsubfolder):
                for filename in os.listdir(dicts_subsubfolder):
                    src = os.path.join(dicts_subsubfolder, filename)
                    dst = os.path.join("DiffSinger", "dictionaries", filename)
                    if os.path.isfile(src):
                        shutil.copy(src, dst)
                shutil.rmtree(dicts_subsubfolder, ignore_errors=True)

            path_mgr.ensure_all_directories()
            hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
            self.notify_status("ดาวน์โหลดและติดตั้งเครื่องมือ DiffSinger + แพตช์ฮาร์ดแวร์เสร็จสมบูรณ์!", level="success", progress=1.0)
        except Exception as e:
            self.show_diagnostic_error(str(e), "การดาวน์โหลดและอัปเดตเครื่องมือ (Update Tools)")
        finally:
            self.is_running_task = False

    def grab_raw_data(self):
        selected = filedialog.askdirectory(title=self.L("rawdata"), initialdir=path_mgr.raw_data_dir)
        if not selected:
            return
        self.all_shits = selected
        os.makedirs(all_shits_not_wav_n_lab, exist_ok=True)
        inspection = path_mgr.inspect_raw_data_folder(self.all_shits)
        self.raw_path_lbl.configure(text=f"โฟลเดอร์ที่เลือก: {self.all_shits}\nสถานะ: {inspection['message_th']}")
        self.log_console(f"[เลือกโฟลเดอร์ข้อมูลดิบ] {self.all_shits} -> {inspection['message_th']}")
        if inspection["valid"]:
            self.notify_status(inspection["message_th"], level="success")
        else:
            self.notify_status(inspection["message_th"], level="warning")

    def run_segment_async(self):
        if not self.all_shits:
            messagebox.showwarning("แจ้งเตือน", "กรุณาเลือกโฟลเดอร์ข้อมูลดิบ (Raw Data Folder) ก่อนเริ่มการเตรียมข้อมูล")
            return
        inspection = path_mgr.inspect_raw_data_folder(self.all_shits)
        if not inspection["valid"]:
            self.show_diagnostic_error("FileNotFoundError: transcriptions.csv or .wav/.lab missing", "การตรวจสอบโฟลเดอร์ข้อมูลดิบ")
            return
        threading.Thread(target=self.run_segment, daemon=True).start()

    def run_segment(self):
        """
        กระบวนการเตรียมข้อมูลดิบ (.wav + .lab) ตัดแบ่งเซกเมนต์ สร้างพจนานุกรม และประเมินระดับเสียง MIDI
        พร้อมระบบสำรองข้อมูลต้นฉบับอัตโนมัติ (Auto-Backup) และการประสานงาน CPU + GPU
        """
        self.is_running_task = True
        try:
            os.chdir(main_path)
            path_mgr.ensure_all_directories()
            self.notify_status("กำลังเริ่มต้นกระบวนการเตรียมข้อมูลและตัดแบ่งไฟล์เสียง (CPU + GPU Cooperative)...", level="running", progress=0.1)

            # 1. Auto-Backup Raw Data before destructive segmentation
            if self.auto_backup_var.get():
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                backup_target = os.path.join(path_mgr.backup_dir, f"{os.path.basename(self.all_shits)}_{timestamp}")
                self.log_console(f"🛡️ [สำรองข้อมูลอัตโนมัติ] กำลังคัดลอกไฟล์ .wav และ .lab ต้นฉบับไปยัง: {backup_target}")
                shutil.copytree(self.all_shits, backup_target, dirs_exist_ok=True)

            # 2. Normalize labels (SP -> pau, br -> AP) and collect phoneme set
            self.notify_status("กำลังจัดรูปแบบป้ายกำกับ (.lab) และสแกนหน่วยเสียงเพื่อสร้างพจนานุกรม...", level="running", progress=0.25)
            phonemes = set()

            def is_excluded(ph):
                return ph in ["pau", "AP", "SP", "sil", ""]

            for root, dirs, files in os.walk(self.all_shits):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for filename in files:
                    if filename.endswith(".lab"):
                        file_path = os.path.join(root, filename)
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            file_data = f.read()
                        file_data = file_data.replace("SP", "pau").replace("br", "AP")
                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(file_data)
                        for line in file_data.splitlines():
                            parts = line.strip().split()
                            if len(parts) >= 3 and not is_excluded(parts[2]):
                                phonemes.add(parts[2])

            out_dict = path_mgr.custom_dict_file
            if phonemes:
                with open(out_dict, "w", encoding="utf-8") as f:
                    for ph in sorted(phonemes):
                        f.write(f"{ph}\t{ph}\n")
                self.log_console(f"✓ สร้างไฟล์พจนานุกรม {out_dict} สำเร็จ (พบหน่วยเสียงทั้งหมด {len(phonemes)} รายการ)")

            # Write vowels.txt, liquids.txt, consonants.txt, and lang.sample.json
            vowel_types = {"a", "i", "u", "e", "o", "N", "M", "NG"}
            liquid_types = {"y", "w", "l", "r"}
            vowel_data, liquid_data, consonant_data = [], [], []

            if os.path.exists(out_dict):
                with open(out_dict, "r", encoding="utf-8") as f:
                    for line in f:
                        if "\t" in line:
                            ph = line.strip().split("\t")[0]
                            if ph and ph[0] in vowel_types:
                                vowel_data.append(ph)
                            elif ph and ph[0] in liquid_types:
                                liquid_data.append(ph)
                            elif ph:
                                consonant_data.append(ph)

            dict_dir = os.path.dirname(out_dict)
            for fname, dlist in [("vowels.txt", sorted(vowel_data)), ("liquids.txt", sorted(liquid_data)), ("consonants.txt", sorted(consonant_data))]:
                with open(os.path.join(dict_dir, fname), "w", encoding="utf-8") as f:
                    f.write(" ".join(dlist))

            phones4json = {"vowels": sorted(vowel_data), "liquids": {liq: True for liq in sorted(liquid_data)}}
            with open(path_mgr.lang_sample_json, "w", encoding="utf-8") as f:
                json.dump(phones4json, f, indent=4)

            with open(path_mgr.db_converter_config_file, "r", encoding="utf-8") as f:
                converter = yaml.safe_load(f) or {}

            max_silence = safe_int(self.maxsil_str.get(), 2)
            max_wav_length = safe_float(self.maxseg_str.get(), 6.0)

            # 3. Run nnsvs-db-converter per speaker folder
            self.notify_status("กำลังตัดแบ่งเซกเมนต์เสียงด้วย nnsvs-db-converter...", level="running", progress=0.5)
            converterpy = os.path.join("nnsvs-db-converter", "db_converter.py")

            for raw_folder_name in sorted(os.listdir(self.all_shits)):
                if raw_folder_name.startswith("."):
                    continue
                raw_folder_path = os.path.normpath(os.path.join(self.all_shits, raw_folder_name))
                if not os.path.isdir(raw_folder_path):
                    continue
                if any(fn.endswith(".lab") for fn in os.listdir(raw_folder_path)):
                    cmdstage = [
                        "python",
                        f'"{converterpy}"',
                        "-l",
                        str(max_wav_length),
                        "-s",
                        str(max_silence),
                        "-L",
                        '"nnsvs-db-converter/lang.sample.json"',
                        "-F",
                        "1600",
                        "--folder",
                        f'"{raw_folder_path}"',
                    ]
                    if self.estimatemidivar.get() == "default":
                        cmdstage.extend(["-m", "-D", "-c"])
                    if self.detectbreathvar.get():
                        cmdstage.extend([
                            "-B",
                            "-v", str(converter.get("voicing_treshold_breath", 0.6)),
                            "-W", str(converter.get("breath_window_size", 0.05)),
                            "-b", str(converter.get("breath_min_length", 0.1)),
                            "-e", str(converter.get("breath_db_threshold", -60)),
                            "-C", str(converter.get("breath_centroid_treshold", 2000)),
                        ])
                    if converter.get("write_label") == "htk":
                        cmdstage.append("-w htk")
                    elif converter.get("write_label") == "aud":
                        cmdstage.append("-w aud")

                    if os.path.exists(converterpy):
                        ok = self.run_cmdA(" ".join(cmdstage), stage_name=f"ตัดแบ่งข้อมูลเสียง ({raw_folder_name})")
                        if not ok:
                            return
                    else:
                        self.log_console(f"[แจ้งเตือน] ไม่พบไฟล์ {converterpy} กรุณากดปุ่ม 'ดาวน์โหลด/อัปเดตเครื่องมือหลัก' ในแท็บที่ 1")

                    # Organize output folder if diffsinger_db was created
                    diff_singer_db_path = os.path.join(raw_folder_path, "diffsinger_db")
                    if os.path.exists(diff_singer_db_path):
                        for fn in os.listdir(raw_folder_path):
                            if fn.endswith(".wav") or fn.endswith(".lab"):
                                os.remove(os.path.join(raw_folder_path, fn))
                        for stuff in os.listdir(diff_singer_db_path):
                            shutil.move(os.path.join(diff_singer_db_path, stuff), os.path.join(raw_folder_path, stuff))
                        shutil.rmtree(diff_singer_db_path, ignore_errors=True)

            # 4. Run SOME Pitch Estimation if selected
            if self.estimatemidivar.get() == "some":
                self.notify_status("กำลังประเมินระดับเสียง MIDI ด้วยโมเดล SOME (CPU + การ์ดจอทำงานร่วมกัน)...", level="running", progress=0.8)
                some_script = os.path.join("SOME", "batch_infer.py")
                some_model = "DiffSinger/checkpoints/SOME/0119_continuous256_5spk/model_ckpt_steps_100000_simplified.ckpt"
                for speaker in sorted(os.listdir(self.all_shits)):
                    if speaker.startswith("."):
                        continue
                    speaker_path = os.path.join(self.all_shits, speaker)
                    if os.path.isdir(speaker_path) and os.path.exists(some_script):
                        cmd_some = f'python "{some_script}" --model "{some_model}" --dataset "{speaker_path}" --overwrite'
                        self.run_cmdA(cmd_some, stage_name=f"ประเมินค่า MIDI ด้วย SOME ({speaker})")

            self.notify_status("เตรียมและตัดแบ่งข้อมูลเสียงเสร็จสมบูรณ์! พร้อมไปต่อในแท็บที่ 3 (การตั้งค่าโมเดล)", level="success", progress=1.0)
        except Exception as e:
            self.show_diagnostic_error(str(e), "การเตรียมและตัดแบ่งข้อมูล (Data Preparation)")
        finally:
            self.is_running_task = False

    def grab_data_folder(self):
        global data_folder
        selected = filedialog.askdirectory(title=self.L("datafolder"), initialdir=path_mgr.raw_data_dir)
        if not selected:
            return
        data_folder = selected
        self.data_folder = selected
        self.load_spk(data_folder)
        self.notify_status(f"โหลดโฟลเดอร์ชุดข้อมูลสำเร็จ: {data_folder} (พบผู้พูด {len(self.spk_info)} รายการ)", level="success")

    def load_spk(self, folder_path: str):
        for widget in self.subframe2.winfo_children():
            widget.destroy()
        self.spk_info = {}
        if not os.path.exists(folder_path):
            return
        spk_folders = sorted([
            f for f in os.listdir(folder_path)
            if os.path.isdir(os.path.join(folder_path, f)) and not f.startswith(".")
        ])
        for folder_id, spk in enumerate(spk_folders):
            folder_name = os.path.basename(spk)
            raw_dir = os.path.join(folder_path, folder_name)
            row_frame = ctk.CTkFrame(master=self.subframe2)
            row_frame.grid(row=folder_id, column=0, sticky="ew", padx=4, pady=3)
            row_frame.grid_columnconfigure((0, 1), weight=1)

            spk_name_box = ctk.CTkEntry(master=row_frame, width=140, font=self.font)
            spk_name_box.insert(0, folder_name)
            spk_name_box.grid(column=0, row=0, padx=8, pady=4, sticky="ew")

            spk_lang_select = ctk.CTkComboBox(
                master=row_frame,
                values=["other", "th", "en", "ja", "zh", "ko", "es", "pt", "sv", "tl"],
                font=self.font,
                width=110,
            )
            spk_lang_select.set("other")
            spk_lang_select.grid(column=1, row=0, padx=8, pady=4)

            spk_id_select = ctk.CTkEntry(master=row_frame, width=55, font=self.font)
            spk_id_select.insert(0, str(folder_id))
            spk_id_select.grid(column=2, row=0, padx=8, pady=4)

            self.spk_info[spk] = (raw_dir, folder_name, spk_lang_select, spk_id_select)

    def ckpt_folder_save(self):
        global ckpt_save_dir
        selected = filedialog.askdirectory(title=self.L("savefolder"), initialdir=path_mgr.diffsinger_ckpts_dir)
        if not selected:
            return
        ckpt_save_dir = selected
        self.ckpt_save_dir = selected
        self.binary_save_dir = os.path.join(ckpt_save_dir, "binary")
        self._update_train_selection_banner()
        self.notify_status(f"เลือกโฟลเดอร์บันทึก Checkpoint: {ckpt_save_dir}", level="info")

    def _update_train_selection_banner(self):
        c_txt = configpath if configpath else "ยังไม่ได้เลือก"
        s_txt = ckpt_save_dir if ckpt_save_dir else "ยังไม่ได้เลือก"
        if hasattr(self, "train_selection_lbl"):
            self.train_selection_lbl.configure(text=f"ไฟล์ Config ที่เลือก: [{c_txt}] | โฟลเดอร์ Checkpoint: [{s_txt}]")

    def write_config(self):
        """
        เขียนไฟล์การตั้งค่า (acoustic.yaml / variance.yaml หรือไฟล์กำหนดเอง)
        พร้อมแก้ไขบั๊ก encoding='utf=8' และบั๊ก ValueError เมื่อจำนวนตัวอย่างเสียงมีน้อยกว่า 3 ไฟล์
        """
        os.chdir(main_path)
        path_mgr.ensure_all_directories()

        selected_config_type = trainselect.get()
        if not selected_config_type:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกประเภทโมเดล (Acoustic หรือ Variance) ก่อนบันทึกการตั้งค่า")
            return
        if not data_folder:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกโฟลเดอร์ข้อมูลที่จัดรูปแบบแล้ว (ปุ่มที่ 1) ก่อนบันทึกการตั้งค่า")
            return
        if not ckpt_save_dir:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกโฟลเดอร์สำหรับบันทึกจุดตรวจสอบ (ปุ่มที่ 2) ก่อนบันทึกการตั้งค่า")
            return

        try:
            enable_random_aug = bool(randaug.get())
            enable_stretch_aug = bool(stretchaug.get())
            duration = bool(traindur.get())
            breathiness = bool(trainbre.get())
            energy = bool(trainene.get())
            pitch = bool(trainpitch.get())
            tension = bool(trainten.get())
            voicing = bool(trainvoc.get())
            pre_type = bool(vr.get())
            ds = bool(preferds.get())
            backbone = bool(wavenet.get())
            save_interval = safe_int(self.saveint_str.get(), 2000)
            batch = safe_int(self.batch_str.get(), 9)

            allspeakers = []
            max_merged_id = 0

            for spk, (raw_dir, folder_name, spk_lang_select, spk_id_select) in self.spk_info.items():
                spk_lang = spk_lang_select.get().strip() or "other"
                merged_id = safe_int(spk_id_select.get(), 0) - (1 if str(spk_id_select.get()).strip() == "0" else 0)
                try:
                    merged_id = max(0, int(str(spk_id_select.get()).strip()))
                except Exception:
                    merged_id = 0
                max_merged_id = max(max_merged_id, merged_id)

                prefixes = []
                trns = os.path.join(raw_dir, "transcriptions.csv")
                if not os.path.exists(trns):
                    self.show_diagnostic_error(f"FileNotFoundError: {trns}", f"การอ่านไฟล์ transcriptions.csv ของผู้พูด {spk}")
                    return

                with open(trns, "r", newline="", encoding="utf-8") as csv_file:
                    csv_reader = csv.reader(csv_file)
                    next(csv_reader, None)
                    for row in csv_reader:
                        if row and len(row) > 0 and row[0].strip():
                            prefixes.append(row[0].strip())

                if not prefixes:
                    self.show_diagnostic_error(f"Not enough samples in {spk} (0 samples found)", f"การตรวจสอบจำนวนตัวอย่างเสียงของ {spk}")
                    return

                # Safe sampling: if < 3 prefixes exist, take all available prefixes and log a clear Thai warning
                sample_k = min(3, len(prefixes))
                test_prefixes = random.sample(prefixes, sample_k)
                if len(prefixes) < 3:
                    self.log_console(
                        f"⚠️ [คำเตือน] ผู้พูด '{spk}' มีไฟล์เสียงเพียง {len(prefixes)} รายการ (น้อยกว่า 3 รายการ) "
                        f"ระบบได้ปรับ test_prefixes เป็น {len(prefixes)} รายการให้อัตโนมัติเพื่อให้เทรนต่อได้!"
                    )

                spk_block = {
                    "raw_data_dir": raw_dir,
                    "speaker": folder_name,
                    "spk_id": merged_id,
                    "language": spk_lang,
                    "test_prefixes": test_prefixes,
                }
                allspeakers.append(spk_block)

            num_spk = max_merged_id + 1 if allspeakers else 1

            with open(path_mgr.langloader_file, "r", encoding="utf-8") as f:
                lang = yaml.safe_load(f) or {"dictionaries": {"other": "dictionaries/custom_dict.txt"}, "extra_phonemes": [], "merge_list": "merged.yaml"}

            # Auto-ensure speaker languages exist in dictionaries
            for s_blk in allspeakers:
                l_code = s_blk["language"]
                if l_code not in lang.get("dictionaries", {}):
                    lang.setdefault("dictionaries", {})[l_code] = "dictionaries/custom_dict.txt"

            merged_loc = os.path.join(path_mgr.diffsinger_dicts_dir, lang.get("merge_list", "merged.yaml"))
            if os.path.exists(merged_loc):
                with open(merged_loc, "r", encoding="utf-8") as f:
                    merges = yaml.safe_load(f) or {"merged_phoneme_groups": []}
            else:
                merges = {"merged_phoneme_groups": []}

            mode = "acoustic" if selected_config_type == 1 else "variance"
            raw_proj_name = (
                config_name.get().strip()
                if adv_on.get() == "on" and config_name.get().strip()
                else (os.path.basename(os.path.normpath(ckpt_save_dir)) or os.path.basename(os.path.normpath(data_folder)) or "default_project")
            )
            project_name = path_mgr.sanitize_project_name(raw_proj_name)
            target_cfg_path = path_mgr.get_project_config_path(project_name, mode)
            binary_dir = path_mgr.get_project_binary_dir(project_name, mode)

            if selected_config_type == 1:
                cfg_data = {
                    "base_config": ["configs/acoustic.yaml"],
                    "datasets": allspeakers,
                    "num_spk": num_spk,
                    "use_spk_id": bool(num_spk > 1),
                    "binary_data_dir": binary_dir,
                    "dictionaries": lang["dictionaries"],
                    "num_lang": len(lang["dictionaries"]),
                    "use_lang_id": bool(len(lang["dictionaries"]) > 1),
                    "extra_phonemes": lang.get("extra_phonemes", []),
                    "merged_phoneme_groups": merges.get("merged_phoneme_groups", []),
                    "augmentation_args": {
                        "random_pitch_shifting": {"enabled": enable_random_aug},
                        "random_time_stretching": {"enabled": enable_stretch_aug},
                    },
                    "use_key_shift_embed": enable_random_aug,
                    "use_speed_embed": enable_stretch_aug,
                    "max_batch_size": int(batch),
                    "val_check_interval": int(save_interval),
                    "use_energy_embed": energy,
                    "use_breathiness_embed": breathiness,
                    "use_tension_embed": tension,
                    "use_voicing_embed": voicing,
                    "hnsep": "vr" if pre_type else "world",
                    "ds_workers": hw_mgr.optimal_workers,
                }
                if backbone:
                    cfg_data["backbone_type"] = "wavenet"
                    cfg_data["backbone_args"] = {"num_channels": 512, "num_layers": 20, "dilation_cycle_length": 4}
                else:
                    cfg_data["backbone_type"] = "lynxnet"
                    cfg_data["backbone_args"] = {
                        "num_channels": 1024,
                        "num_layers": 6,
                        "kernel_size": 31,
                        "dropout_rate": 0.0,
                        "strong_cond": True,
                    }
            else:
                cfg_data = {
                    "base_config": ["configs/variance.yaml"],
                    "diff_loss_type": "l1",
                    "main_loss_type": "l1",
                    "num_spk": num_spk,
                    "use_spk_id": bool(num_spk > 1),
                    "datasets": allspeakers,
                    "dictionaries": lang["dictionaries"],
                    "extra_phonemes": lang.get("extra_phonemes", []),
                    "merged_phoneme_groups": merges.get("merged_phoneme_groups", []),
                    "num_lang": len(lang["dictionaries"]),
                    "use_lang_id": bool(len(lang["dictionaries"]) > 1),
                    "binary_data_dir": binary_dir,
                    "max_batch_size": int(batch),
                    "val_check_interval": int(save_interval),
                    "predict_dur": duration,
                    "predict_energy": energy,
                    "predict_breathiness": breathiness,
                    "predict_pitch": pitch,
                    "predict_tension": tension,
                    "predict_voicing": voicing,
                    "use_melody_encoder": pitch,
                    "binarization_args": {"prefer_ds": ds},
                    "hnsep": "vr" if pre_type else "world",
                    "ds_workers": hw_mgr.optimal_workers,
                }
                if backbone:
                    cfg_data["variances_prediction_args"] = {
                        "backbone_type": "lynxnet",
                        "backbone_args": {"num_channels": 384, "num_layers": 6, "dropout_rate": 0.0, "strong_cond": True},
                    }
                    cfg_data["pitch_prediction_args"] = {
                        "backbone_type": "lynxnet",
                        "backbone_args": {"num_channels": 512, "num_layers": 6, "dropout_rate": 0.0, "strong_cond": True},
                    }
                else:
                    cfg_data["variances_prediction_args"] = {
                        "backbone_type": "wavenet",
                        "backbone_args": {"num_channels": 192, "num_layers": 10, "dilation_cycle_length": 4},
                    }
                    cfg_data["pitch_prediction_args"] = {
                        "backbone_type": "wavenet",
                        "backbone_args": {"num_channels": 256, "num_layers": 20, "dilation_cycle_length": 5},
                    }

            _write_yaml_atomic(target_cfg_path, cfg_data)

            global configpath
            configpath = target_cfg_path
            self._update_train_selection_banner()
            self.notify_status(f"บันทึกไฟล์การตั้งค่าสำเร็จที่: {target_cfg_path} (พร้อมสำหรับแท็บที่ 4 ทันที!)", level="success", progress=1.0)
            self.log_console(f"✓ [บันทึกการตั้งค่าสำเร็จ] {target_cfg_path}")
            log_ok(
                f"บันทึกไฟล์ Config ประจำโปรเจกต์ที่ {target_cfg_path} สำเร็จ (ไม่แก้ไข configs/)",
                f"Saved thin per-project config at {target_cfg_path} (configs/ kept immutable).",
                code="DS-GUI-CFG",
            )
        except Exception as e:
            self.show_diagnostic_error(str(e), "การบันทึกไฟล์การตั้งค่า (Save Configuration)")

    # ==========================================================================
    # Langloader Modal Window (Fixed Z-Order, Resizable 850x620, File Browser)
    # ==========================================================================
    def langeditor(self):
        global editor, langloader, dictbox, exphbox, mergebox
        path_mgr.ensure_all_directories()

        editor = ctk.CTkToplevel(self)
        editor.geometry("850x620")
        editor.minsize(720, 500)
        editor.resizable(True, True)
        editor.title("DELTA SYNTH — จัดการพจนานุกรมและหน่วยเสียง (Langloader Editor)")
        editor.transient(self.winfo_toplevel())
        editor.lift()
        editor.focus_force()

        editor.grid_columnconfigure(0, weight=1)
        editor.grid_rowconfigure(1, weight=1)

        with open(path_mgr.langloader_file, "r", encoding="utf-8") as load_lang:
            langloader = yaml.safe_load(load_lang) or {"dictionaries": {"other": "dictionaries/custom_dict.txt"}, "extra_phonemes": [], "merge_list": "merged.yaml"}

        ctk.CTkLabel(
            editor,
            text="📖 ตั้งค่าพจนานุกรมภาษา (Dictionaries), หน่วยเสียงส่วนกลาง (Extra Phonemes) และไฟล์รวมหน่วยเสียง (Merge List)",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, padx=16, pady=(12, 6), sticky="w")

        dictframe = ctk.CTkFrame(master=editor)
        dictframe.grid(row=1, column=0, sticky="nsew", padx=16, pady=6)
        dictframe.grid_columnconfigure(1, weight=1)
        dictframe.grid_rowconfigure(0, weight=1)

        ctk.CTkLabel(dictframe, text=self.L("dicts"), font=self.font_bold).grid(row=0, column=0, padx=12, pady=10, sticky="nw")
        dictbox = tk.Listbox(dictframe, width=60, height=10, bg="#0B0F17", fg="#F0F6FC", selectbackground="#0D9DB7", font=(font_th, 12))
        dictbox.grid(row=0, column=1, sticky="nsew", padx=12, pady=10)
        self.update_dictbox()

        buttonframe1 = ctk.CTkFrame(master=editor)
        buttonframe1.grid(row=2, column=0, sticky="ew", padx=16, pady=6)
        buttonframe1.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(buttonframe1, text="➕ " + self.L("add_dict"), command=self.add_entry, font=self.font_bold).grid(row=0, column=0, pady=8, padx=10, sticky="ew")
        ctk.CTkButton(buttonframe1, text="📂 เลือกไฟล์พจนานุกรมจากเครื่อง...", command=self.browse_and_add_dict, font=self.font_bold).grid(row=0, column=1, pady=8, padx=10, sticky="ew")
        ctk.CTkButton(buttonframe1, text="🗑️ " + self.L("del_dict"), command=self.remove_entry, font=self.font_bold, fg_color="#DC2626", hover_color="#EF4444").grid(row=0, column=2, pady=8, padx=10, sticky="ew")

        formatted_phonemes = ", ".join(langloader.get("extra_phonemes", []))
        exphframe = ctk.CTkFrame(master=editor)
        exphframe.grid(row=3, column=0, sticky="ew", padx=16, pady=6)
        exphframe.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(exphframe, text=self.L("ext_ph") + " (ตัวอย่าง: AP, SP, pau, sil, br)", font=self.font_bold).grid(row=0, column=0, padx=12, pady=8, sticky="w")
        exphbox = ctk.CTkEntry(exphframe, font=self.font)
        exphbox.grid(row=0, column=1, sticky="ew", padx=12, pady=8)
        exphbox.insert(tk.END, formatted_phonemes)

        mergeframe = ctk.CTkFrame(master=editor)
        mergeframe.grid(row=4, column=0, sticky="ew", padx=16, pady=6)
        mergeframe.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(mergeframe, text=self.L("merge") + " (ตัวอย่าง: merged.yaml)", font=self.font_bold).grid(row=0, column=0, padx=12, pady=8, sticky="w")
        mergebox = ctk.CTkEntry(mergeframe, font=self.font)
        mergebox.grid(row=0, column=1, sticky="ew", padx=12, pady=8)
        mergebox.insert(tk.END, langloader.get("merge_list", "merged.yaml"))

        ctk.CTkButton(editor, text="💾 " + self.L("langsave"), command=self.updatelangloader, font=self.font_bold, height=42, fg_color="#059669", hover_color="#10B981").grid(row=5, column=0, padx=16, pady=12, sticky="ew")

    def update_dictbox(self):
        dictbox.delete(0, tk.END)
        for key, val in langloader.get("dictionaries", {}).items():
            dictbox.insert(tk.END, f"{key}: {val}")

    def add_entry(self):
        language = simpledialog.askstring("เพิ่มรหัสภาษา", "กรอกรหัสภาษา (เช่น th, en, ja, other):", parent=editor)
        if language:
            phoneme_file = simpledialog.askstring(
                "ระบุพาธไฟล์พจนานุกรม",
                f"กรอกพาธไฟล์พจนานุกรมสำหรับภาษา '{language}' (เช่น dictionaries/custom_dict.txt):",
                initialvalue="dictionaries/custom_dict.txt",
                parent=editor,
            )
            if phoneme_file:
                langloader.setdefault("dictionaries", {})[language.strip()] = phoneme_file.strip()
                self.update_dictbox()

    def browse_and_add_dict(self):
        language = simpledialog.askstring("เพิ่มรหัสภาษา", "กรอกรหัสภาษา (เช่น th, en, ja, other):", initialvalue="th", parent=editor)
        if not language:
            return
        chosen = filedialog.askopenfilename(
            title="เลือกไฟล์พจนานุกรม (.txt)",
            initialdir=path_mgr.diffsinger_dicts_dir,
            filetypes=[("Dictionary TXT", "*.txt"), ("All files", "*.*")],
        )
        if chosen:
            rel_p = os.path.relpath(chosen, path_mgr.diffsinger_dir).replace("\\", "/")
            langloader.setdefault("dictionaries", {})[language.strip()] = rel_p
            self.update_dictbox()

    def remove_entry(self):
        try:
            index = dictbox.curselection()[0]
            language = list(langloader["dictionaries"].keys())[index]
            del langloader["dictionaries"][language]
            self.update_dictbox()
        except IndexError:
            pass

    def updatelangloader(self):
        new_phonemes_str = exphbox.get()
        new_phonemes_list = [item.strip() for item in new_phonemes_str.split(",") if item.strip()]
        langloader["extra_phonemes"] = new_phonemes_list
        langloader["merge_list"] = mergebox.get().strip() or "merged.yaml"
        with open(path_mgr.langloader_file, "w", encoding="utf-8") as langdump:
            yaml.dump(langloader, langdump, allow_unicode=True, sort_keys=False)
        self.notify_status("บันทึกการตั้งค่าพจนานุกรมภาษา (langloader.yaml) เรียบร้อยแล้ว!", level="success")
        editor.destroy()

    # ==========================================================================
    # Binarize & Training Methods (Universal Hardware & Non-Blocking)
    # ==========================================================================
    def tensor_patch(self):
        patched = hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
        self.notify_status(
            f"ติดตั้งแพตช์เร่งความเร็ว Tensor Cores + DirectML + ROCm + CPU Hybrid สำเร็จ ({len(patched)} ไฟล์)!",
            level="success",
        )

    def load_config_function(self):
        global configpath
        selected = filedialog.askopenfilename(
            title=self.L("step1"),
            initialdir=path_mgr.diffsinger_data_dir,
            filetypes=[("Config files", "*.yaml")],
        )
        if selected:
            configpath = selected
            self._update_train_selection_banner()
            self.notify_status(f"เลือกไฟล์ Config สำหรับการฝึกสอน: {configpath}", level="info")

    def binarize_async(self):
        if not configpath:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณากดปุ่ม '1. เลือกไฟล์การตั้งค่า (.yaml)' ก่อนรันการประมวลผลไบนารี (Binarize)")
            return
        threading.Thread(target=self.binarize, daemon=True).start()

    def binarize(self):
        """ประมวลผลข้อมูลไบนารีโดยใช้ CPU + การ์ดจอ (CUDA / DirectML / ROCm / MPS) ร่วมกัน"""
        self.is_running_task = True
        try:
            os.chdir(main_path)
            self.notify_status("กำลังประมวลผลข้อมูลไบนารี (Binarize Dataset) ด้วย CPU + การ์ดจอ...", level="running", progress=0.3)
            cmd = f'"{sys.executable}" scripts/binarize.py --config "{configpath}"'
            ok = self._execute_command_streaming(
                cmd,
                env_name="difftrainerA",
                cwd=path_mgr.diffsinger_dir,
                stage_name="การประมวลผลข้อมูลไบนารี (Binarize Dataset)",
            )
            if ok:
                self.notify_status("ประมวลผลข้อมูลไบนารี (Binarize) เสร็จสมบูรณ์! พร้อมเริ่มการฝึกสอน (ปุ่ม 3b)", level="success", progress=1.0)
        finally:
            self.is_running_task = False

    def train_function_async(self, reset: bool = True):
        if not configpath or not ckpt_save_dir:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกทั้ง '1. ไฟล์การตั้งค่า (.yaml)' และ '2. โฟลเดอร์จุดตรวจสอบ (Checkpoint)' ก่อนเริ่มฝึกสอน")
            return
        threading.Thread(target=self.train_function, args=(reset,), daemon=True).start()

    def train_function(self, reset: bool = True):
        """เริ่มการฝึกสอนโมเดล DiffSinger รองรับทั้งการเริ่มใหม่และฝึกสอนต่อจาก Checkpoint เดิม"""
        self.is_running_task = True
        try:
            os.chdir(main_path)
            mode_label = "เริ่มการฝึกสอนใหม่" if reset else "ฝึกสอนต่อจาก Checkpoint ล่าสุด"
            self.notify_status(
                f"กำลังเดินเครื่อง [{mode_label}] โหมดฮาร์ดแวร์: {self.hw_mode.get()} (ดูสถานะสดด้านล่าง)...",
                level="running",
                progress=0.5,
            )
            exp_name = _resolve_exp_name_from_dir(ckpt_save_dir, path_mgr.diffsinger_ckpts_dir)
            cmd_parts = [f'"{sys.executable}"', "scripts/train.py", "--config", f'"{configpath}"', "--exp_name", f'"{exp_name}"']
            if reset:
                cmd_parts.append("--reset")
            ok = self._execute_command_streaming(
                " ".join(cmd_parts),
                env_name="difftrainerA",
                cwd=path_mgr.diffsinger_dir,
                stage_name=f"การฝึกสอนโมเดล ({mode_label})",
            )
            if ok:
                self.notify_status("การฝึกสอนโมเดลเสร็จสมบูรณ์!", level="success", progress=1.0)
        finally:
            self.is_running_task = False

    # ==========================================================================
    # ONNX Export & OpenUtau Packaging (Fixed Folder Collision Bug)
    # ==========================================================================
    def onnx_folder_save(self):
        global onnx_folder_dir
        selected = filedialog.askdirectory(title="เลือกโฟลเดอร์ส่งออก ONNX", initialdir=path_mgr.diffsinger_dir)
        if selected:
            onnx_folder_dir = selected

    def run_onnx_export_async(self):
        threading.Thread(target=self._export_onnx_common, args=(expselect.get(),), daemon=True).start()

    def run_onnx_export2_async(self):
        threading.Thread(target=self._export_onnx_common, args=(expselect2.get(),), daemon=True).start()

    def run_onnx_export(self):
        self._export_onnx_common(expselect.get())

    def run_onnx_export2(self):
        self._export_onnx_common(expselect2.get())

    def _export_onnx_common(self, export_check: int):
        """
        ส่งออกโมเดลเป็น ONNX อย่างปลอดภัย (แก้ไขบั๊กการตั้งชื่อโฟลเดอร์ acoustic/variance ชนกัน
        และใช้ชื่อ experiment สัมพัทธ์สำหรับ scripts/export.py --exp)
        """
        if not ckpt_save_dir:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกโฟลเดอร์จุดตรวจสอบ (Checkpoint Folder) ก่อนส่งออก ONNX")
            return
        if export_check not in (1, 2):
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกประเภทโมเดลที่ต้องการส่งออก (Acoustic หรือ Variance)")
            return

        self.is_running_task = True
        try:
            os.chdir(main_path)
            ckpt_save_abs = os.path.abspath(ckpt_save_dir)
            exp_name = _resolve_exp_name_from_dir(ckpt_save_abs, path_mgr.diffsinger_ckpts_dir)
            onnx_out_abs = os.path.join(ckpt_save_abs, "onnx")

            if os.path.exists(onnx_out_abs):
                onnx_bak = os.path.join(ckpt_save_abs, f"onnx_backup_{int(time.time())}")
                shutil.move(onnx_out_abs, onnx_bak)
                self.log_console(f"📦 สำรองโฟลเดอร์ onnx เดิมไว้ที่: {onnx_bak}")
            os.makedirs(onnx_out_abs, exist_ok=True)

            # Ensure spk_map.json exists and sanitize duplicate speaker IDs
            spkmap = os.path.join(ckpt_save_abs, "spk_map.json")
            if not os.path.exists(spkmap):
                with open(spkmap, "w", encoding="utf-8") as f:
                    json.dump({"default_speaker": 0}, f)
            else:
                with open(spkmap, "r", encoding="utf-8") as file:
                    data = json.load(file)
                result = {}
                seen_values = defaultdict(list)
                for key, value in data.items():
                    seen_values[value].append(key)
                for value, keys in seen_values.items():
                    if len(keys) > 1:
                        min_length = min(len(k) for k in keys)
                        common_prefix = ""
                        for i in range(min_length):
                            char_set = set(k[i] for k in keys)
                            if len(char_set) != 1:
                                break
                            common_prefix += char_set.pop()
                        common_prefix = common_prefix.rstrip("-_.")
                        result[common_prefix if common_prefix else min(keys, key=len)] = value
                    else:
                        result[keys[0]] = value
                with open(spkmap, "w", encoding="utf-8") as file:
                    json.dump(result, file, ensure_ascii=False)

            exp_type_str = "acoustic" if export_check == 1 else "variance"
            self.notify_status(f"กำลังแปลงและส่งออกโมเดล {exp_type_str.upper()} เป็นไฟล์ ONNX...", level="running", progress=0.4)

            cmd = f'"{sys.executable}" scripts/export.py {exp_type_str} --exp "{exp_name}" --out "{onnx_out_abs}"'
            ok = self._execute_command_streaming(
                cmd,
                env_name="difftrainerB",
                cwd=path_mgr.diffsinger_dir,
                stage_name=f"ส่งออกไฟล์ ONNX ({exp_type_str})",
            )
            if not ok:
                return

            # Safely organize exported files without corrupting filenames when prefix == 'acoustic' or 'variance'
            mv_basename = os.path.dirname(ckpt_save_abs)
            exts = (".onnx", ".emb", "dictionary.txt", "phonemes.txt", "languages.json", "phonemes.json")
            for filename in os.listdir(mv_basename):
                src_p = os.path.join(mv_basename, filename)
                if os.path.isfile(src_p) and filename.endswith(exts):
                    shutil.move(src_p, os.path.join(onnx_out_abs, filename))

            prefix = os.path.basename(ckpt_save_abs)
            with safe_chdir(onnx_out_abs):
                wronnx = prefix + ".onnx"
                if export_check == 1 and os.path.exists(wronnx) and wronnx != "acoustic.onnx":
                    os.replace(wronnx, "acoustic.onnx")
                for fileName in list(os.listdir(".")):
                    if fileName.startswith(prefix + ".") and fileName != "acoustic.onnx" and fileName != "variance.onnx":
                        new_name = fileName[len(prefix) + 1:]
                        if new_name and not new_name.startswith("."):
                            os.replace(fileName, new_name)

            self.notify_status(f"ส่งออกโมเดล {exp_type_str.upper()} เป็น ONNX เสร็จสมบูรณ์ที่: {onnx_out_abs}", level="success", progress=1.0)
        except Exception as e:
            self.show_diagnostic_error(str(e), "การส่งออกโมเดลเป็น ONNX")
        finally:
            self.is_running_task = False

    def get_aco_folder(self):
        global aco_folder_dir, aco_folder_onnx, aco_config
        selected = filedialog.askdirectory(title=self.L("getaco"), initialdir=path_mgr.diffsinger_ckpts_dir)
        if selected:
            aco_folder_dir = selected
            aco_folder_onnx = os.path.join(aco_folder_dir, "onnx")
            aco_config = os.path.join(aco_folder_dir, "config.yaml")
            self.notify_status(f"เลือกโฟลเดอร์ Acoustic Checkpoint: {aco_folder_dir}", level="info")

    def get_var_folder(self):
        global var_folder_dir, var_folder_onnx, var_config
        selected = filedialog.askdirectory(title=self.L("getvar"), initialdir=path_mgr.diffsinger_ckpts_dir)
        if selected:
            var_folder_dir = selected
            var_folder_onnx = os.path.join(var_folder_dir, "onnx")
            var_config = os.path.join(var_folder_dir, "config.yaml")
            self.notify_status(f"เลือกโฟลเดอร์ Variance Checkpoint: {var_folder_dir}", level="info")

    def get_dur_folder(self):
        global dur_folder_dir, dur_folder_onnx, dur_config
        selected = filedialog.askdirectory(title=self.L("dur"), initialdir=path_mgr.diffsinger_ckpts_dir)
        if selected:
            dur_folder_dir = selected
            dur_folder_onnx = os.path.join(dur_folder_dir, "onnx")
            dur_config = os.path.join(dur_folder_dir, "config.yaml")
            self.notify_status(f"เลือกโฟลเดอร์ Duration Checkpoint: {dur_folder_dir}", level="info")

    def get_pitch_folder(self):
        global pitch_folder_dir, pitch_folder_onnx, pitch_config
        selected = filedialog.askdirectory(title=self.L("pit"), initialdir=path_mgr.diffsinger_ckpts_dir)
        if selected:
            pitch_folder_dir = selected
            pitch_folder_onnx = os.path.join(pitch_folder_dir, "onnx")
            pitch_config = os.path.join(pitch_folder_dir, "config.yaml")
            self.notify_status(f"เลือกโฟลเดอร์ Pitch Checkpoint: {pitch_folder_dir}", level="info")

    def get_vocoder(self):
        selected = filedialog.askopenfilename(
            title=self.L("vocoder"),
            initialdir=path_mgr.diffsinger_ckpts_dir,
            filetypes=[("ONNX files", "*.onnx")],
        )
        if selected:
            self.vocoder_onnx = selected
            self.notify_status(f"เลือกไฟล์ Custom Vocoder: {self.vocoder_onnx}", level="info")

    def get_OU_folder(self):
        global ou_export_location
        selected = filedialog.askdirectory(title=self.L("ousave"), initialdir=path_mgr.openutau_export_dir)
        if selected:
            ou_export_location = selected
            self.notify_status(f"เลือกโฟลเดอร์บันทึกตัวนักร้อง OpenUtau: {ou_export_location}", level="info")

    def run_OU_config(self):
        """สร้างโฟลเดอร์และไฟล์ตั้งค่าตัวนักร้องสำหรับโปรแกรม OpenUtau (โหมดพื้นฐาน)"""
        if not aco_folder_onnx or not var_folder_onnx:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกโฟลเดอร์ Checkpoint ของทั้ง Acoustic และ Variance ก่อนสร้างตัวนักร้อง OpenUtau")
            return
        try:
            os.chdir(main_path)
            ou_name = ou_name_var.get().strip() or "DELTA_ThaiSinger_V1"
            ou_name_stripped = "".join(ou_name.split())
            main_stuff = os.path.join(ou_export_location, ou_name_stripped)

            for sub in ["dsmain", "embeds", "dsdur", "dsdur/embeds"]:
                os.makedirs(os.path.join(main_stuff, sub), exist_ok=True)
            if os.path.exists(os.path.join(var_folder_onnx, "variance.onnx")):
                os.makedirs(os.path.join(main_stuff, "dsvariance", "embeds"), exist_ok=True)
            if os.path.exists(os.path.join(var_folder_onnx, "pitch.onnx")):
                os.makedirs(os.path.join(main_stuff, "dspitch", "embeds"), exist_ok=True)

            with open(os.path.join(main_stuff, "character.txt"), "w", encoding="utf-8") as f:
                f.write(f"name={ou_name}\n")
            with open(os.path.join(main_stuff, "character.yaml"), "w", encoding="utf-8") as f:
                f.write("default_phonemizer: OpenUtau.Core.DiffSinger.DiffSingerPhonemizer\nsinger_type: diffsinger\n")

            for fn in ["acoustic.onnx", "phonemes.json", "languages.json"]:
                src = os.path.join(aco_folder_onnx, fn)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(main_stuff, "dsmain"))

            if os.path.exists(os.path.join(aco_folder_onnx, "dsconfig.yaml")):
                shutil.copy(os.path.join(aco_folder_onnx, "dsconfig.yaml"), main_stuff)
            if os.path.exists(os.path.join(var_folder_onnx, "linguistic.onnx")):
                shutil.copy(os.path.join(var_folder_onnx, "linguistic.onnx"), os.path.join(main_stuff, "dsmain"))

            acoustic_embeds, acoustic_color_suffix = [], []
            if os.path.exists(aco_folder_onnx):
                for file in sorted(os.listdir(aco_folder_onnx)):
                    if file.endswith(".emb"):
                        shutil.copy(os.path.join(aco_folder_onnx, file), os.path.join(main_stuff, "embeds"))
                        emb_base = os.path.splitext(file)[0]
                        acoustic_embeds.append("embeds/" + emb_base)
                        acoustic_color_suffix.append(emb_base)

            variance_embeds = []
            if os.path.exists(var_folder_onnx):
                var_emb_files = [f for f in sorted(os.listdir(var_folder_onnx)) if f.endswith(".emb")]
                for target_onnx, target_sub in [("dur.onnx", "dsdur"), ("variance.onnx", "dsvariance"), ("pitch.onnx", "dspitch")]:
                    src_onnx = os.path.join(var_folder_onnx, target_onnx)
                    if os.path.exists(src_onnx):
                        shutil.copy(src_onnx, os.path.join(main_stuff, target_sub))
                        for emb_file in var_emb_files:
                            shutil.copy(os.path.join(var_folder_onnx, emb_file), os.path.join(main_stuff, target_sub, "embeds"))
                for file in var_emb_files:
                    variance_embeds.append("embeds/" + os.path.splitext(file)[0])

            subbanks = [
                {"color": f"{i:02}: {col}", "suffix": suf}
                for i, (col, suf) in enumerate(zip(acoustic_color_suffix, acoustic_embeds), start=1)
            ]
            if subbanks:
                with open(os.path.join(main_stuff, "character.yaml"), "r", encoding="utf-8") as f:
                    char_cfg = yaml.safe_load(f) or {}
                char_cfg["subbanks"] = subbanks
                with open(os.path.join(main_stuff, "character.yaml"), "w", encoding="utf-8") as f:
                    yaml.dump(char_cfg, f, allow_unicode=True)

            with open(os.path.join(main_stuff, "character.yaml"), "a", encoding="utf-8") as f:
                f.write("\ntext_file_encoding: utf-8\n\nimage:\nportrait:\nportrait_opacity: 0.45\n")

            main_dsconfig_path = os.path.join(main_stuff, "dsconfig.yaml")
            dsconfig_data = {}
            if os.path.exists(main_dsconfig_path):
                with open(main_dsconfig_path, "r", encoding="utf-8") as f:
                    dsconfig_data = yaml.safe_load(f) or {}
            dsconfig_data["acoustic"] = "dsmain/acoustic.onnx"
            dsconfig_data["phonemes"] = "dsmain/phonemes.json"
            dsconfig_data["languages"] = "dsmain/languages.json"
            dsconfig_data["vocoder"] = "nsf_hifigan"
            dsconfig_data["singer_type"] = "diffsinger"
            if subbanks:
                dsconfig_data["speakers"] = acoustic_embeds
            with open(main_dsconfig_path, "w", encoding="utf-8") as f:
                yaml.dump(dsconfig_data, f, sort_keys=False)

            if self.vocoder_onnx and os.path.exists(self.vocoder_onnx):
                os.makedirs(os.path.join(main_stuff, "dsvocoder"), exist_ok=True)
                vocoder_folder = os.path.dirname(self.vocoder_onnx)
                vocoder_file = os.path.basename(self.vocoder_onnx)
                vocoder_name = os.path.splitext(vocoder_file)[0]
                shutil.copy(self.vocoder_onnx, os.path.join(main_stuff, "dsvocoder"))
                voc_yml = os.path.join(vocoder_folder, "vocoder.yaml")
                if os.path.exists(voc_yml):
                    shutil.copy(voc_yml, os.path.join(main_stuff, "dsvocoder"))
                dsconfig_data["vocoder"] = vocoder_name
                with open(main_dsconfig_path, "w", encoding="utf-8") as f:
                    yaml.dump(dsconfig_data, f, sort_keys=False)

            self.notify_status(f"สร้างแพ็กเกจนักร้อง OpenUtau สำเร็จที่: {main_stuff}", level="success", progress=1.0)
            messagebox.showinfo("สร้างนักร้อง OpenUtau สำเร็จ!", f"บันทึกโฟลเดอร์นักร้องไว้ที่:\n{main_stuff}")
        except Exception as e:
            self.show_diagnostic_error(str(e), "การส่งออกตัวนักร้อง OpenUtau (Basic Export)")

    def run_adv_config(self):
        """สร้างโฟลเดอร์และไฟล์ตั้งค่าตัวนักร้องสำหรับโปรแกรม OpenUtau (โหมดขั้นสูง)"""
        if not aco_folder_onnx or not dur_folder_onnx:
            messagebox.showwarning("ข้อมูลไม่ครบถ้วน", "กรุณาเลือกโฟลเดอร์ Checkpoint ของ Acoustic และ Duration อย่างน้อยก่อนส่งออกขั้นสูง")
            return
        try:
            os.chdir(main_path)
            ou_name = ou_name_var2.get().strip() or "DELTA_ThaiSinger_Adv_V1"
            ou_name_stripped = "".join(ou_name.split())
            main_stuff = os.path.join(ou_export_location, ou_name_stripped)

            for sub in ["dsmain", "embeds", "dsdur", "dsdur/embeds"]:
                os.makedirs(os.path.join(main_stuff, sub), exist_ok=True)
            if var_folder_onnx:
                os.makedirs(os.path.join(main_stuff, "dsvariance", "embeds"), exist_ok=True)
            if pitch_folder_onnx:
                os.makedirs(os.path.join(main_stuff, "dspitch", "embeds"), exist_ok=True)

            with open(os.path.join(main_stuff, "character.txt"), "w", encoding="utf-8") as f:
                f.write(f"name={ou_name}\n")
            with open(os.path.join(main_stuff, "character.yaml"), "w", encoding="utf-8") as f:
                f.write("default_phonemizer: OpenUtau.Core.DiffSinger.DiffSingerPhonemizer\nsinger_type: diffsinger\n")

            for fn in ["acoustic.onnx", "phonemes.json", "languages.json"]:
                src = os.path.join(aco_folder_onnx, fn)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(main_stuff, "dsmain"))
            if os.path.exists(os.path.join(aco_folder_onnx, "dsconfig.yaml")):
                shutil.copy(os.path.join(aco_folder_onnx, "dsconfig.yaml"), main_stuff)
            if os.path.exists(os.path.join(dur_folder_onnx, "linguistic.onnx")):
                shutil.copy(os.path.join(dur_folder_onnx, "linguistic.onnx"), os.path.join(main_stuff, "dsmain"))

            self.notify_status(f"สร้างแพ็กเกจนักร้อง OpenUtau (ขั้นสูง) สำเร็จที่: {main_stuff}", level="success", progress=1.0)
            messagebox.showinfo("สร้างนักร้อง OpenUtau (ขั้นสูง) สำเร็จ!", f"บันทึกโฟลเดอร์นักร้องไว้ที่:\n{main_stuff}")
        except Exception as e:
            self.show_diagnostic_error(str(e), "การส่งออกตัวนักร้อง OpenUtau (Advanced Export)")


class App(ctk.CTk):
    """
    หน้าต่างหลักของโปรแกรม DELTA SYNTH — DiffSinger AI Training Studio v3.0.0
    ขยายขนาดเต็มจออัตโนมัติ (Maximized / Fullscreen Responsive)
    พร้อมแถบควบคุมด่วนด้านบน และแผงมอนิเตอร์สถานะการทำงานสดด้านล่างตลอดเวลา
    """

    def __init__(self):
        super().__init__()
        os.chdir(main_path)

        self.title(f"{APP_NAME} v{APP_VERSION} — Universal Hardware Edition (CUDA / DirectML / ROCm / CPU+GPU Hybrid)")
        self.geometry("1600x960")
        self.minsize(1200, 780)
        self.resizable(True, True)
        self.is_fullscreen = False

        # Maximize window by default so the user gets a full-screen wide workspace
        try:
            if is_windows():
                self.state("zoomed")
            elif is_linux():
                self.attributes("-zoomed", True)
        except Exception:
            pass

        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Escape>", lambda e: self.exit_fullscreen())

        icon_file = os.path.join(main_path, "assets", "hard-drive.png")
        if os.path.exists(icon_file):
            try:
                self.iconpath = ImageTk.PhotoImage(file=icon_file)
                self.wm_iconbitmap()
                self.iconphoto(False, self.iconpath)
            except Exception:
                pass

        self.font_ui = ctk.CTkFont(family=font_th, size=14)
        self.font_ui_bold = ctk.CTkFont(family=font_th, size=15, weight="bold")
        self.font_banner = ctk.CTkFont(family=font_th, size=18, weight="bold")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=1)

        self._build_top_delta_synth_bar()
        self.create_widgets()
        self._build_bottom_live_monitor()

    def _build_top_delta_synth_bar(self):
        topbar = ctk.CTkFrame(self, corner_radius=8)
        topbar.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 4))
        topbar.grid_columnconfigure(1, weight=1)

        brand_lbl = ctk.CTkLabel(
            topbar,
            text=f"💠 DELTA SYNTH STUDIO v{APP_VERSION}",
            font=self.font_banner,
            text_color="#18CFEF",
        )
        brand_lbl.grid(row=0, column=0, padx=14, pady=8, sticky="w")

        hw_badge = ctk.CTkLabel(
            topbar,
            text=f"ฮาร์ดแวร์: {hw_info['gpu_vendor']} + CPU {hw_info['cpu_cores']} Cores (Hybrid Ready)",
            font=self.font_ui_bold,
            text_color="#10B981",
        )
        hw_badge.grid(row=0, column=1, padx=10, pady=8, sticky="w")

        btn_bar = ctk.CTkFrame(topbar, fg_color="transparent")
        btn_bar.grid(row=0, column=2, padx=10, pady=6, sticky="e")

        ctk.CTkButton(
            btn_bar,
            text="🎵 ทดสอบเสียง (Quick Inference)",
            command=self.launch_quick_inference,
            font=self.font_ui_bold,
            width=210,
            height=34,
        ).grid(row=0, column=0, padx=5)

        ctk.CTkButton(
            btn_bar,
            text="📈 เปิดกราฟ TensorBoard",
            command=self.launch_tensorboard,
            font=self.font_ui_bold,
            width=180,
            height=34,
        ).grid(row=0, column=1, padx=5)

        ctk.CTkButton(
            btn_bar,
            text="📂 เปิดโฟลเดอร์โปรเจกต์",
            command=lambda: self.open_local_folder(main_path),
            font=self.font_ui,
            width=165,
            height=34,
        ).grid(row=0, column=2, padx=5)

        self.fs_btn = ctk.CTkButton(
            btn_bar,
            text="🖥️ เต็มจอ (F11)",
            command=self.toggle_fullscreen,
            font=self.font_ui,
            width=125,
            height=34,
        )
        self.fs_btn.grid(row=0, column=3, padx=5)

    def create_widgets(self):
        self.tab_view = tabview(master=self, app_ref=self)
        self.tab_view.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)

    def rebuild_tabs(self):
        self.create_widgets()

    def _build_bottom_live_monitor(self):
        """
        แผงแสดงสถานะการทำงานและการแจ้งเตือนภาษาไทยแบบเรียลไทม์ (Visible at all times)
        """
        monitor = ctk.CTkFrame(self, corner_radius=8)
        monitor.grid(row=2, column=0, sticky="nsew", padx=12, pady=(4, 10))
        monitor.grid_columnconfigure(0, weight=1)
        monitor.grid_rowconfigure(2, weight=1)

        status_row = ctk.CTkFrame(monitor, fg_color="transparent")
        status_row.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(6, 2))
        status_row.grid_columnconfigure(0, weight=1)

        self.status_banner_lbl = ctk.CTkLabel(
            status_row,
            text="🟢 สถานะระบบ (DELTA SYNTH Live Monitor): พร้อมทำงาน — CPU และการ์ดจอพร้อมประสานงานตั้งแต่ต้นจนจบ",
            font=self.font_ui_bold,
            text_color="#10B981",
             anchor="w",
        )
        self.status_banner_lbl.grid(row=0, column=0, sticky="w")

        ctrl_btns = ctk.CTkFrame(status_row, fg_color="transparent")
        ctrl_btns.grid(row=0, column=1, sticky="e")

        ctk.CTkButton(
            ctrl_btns,
            text="📋 คัดลอกบันทึก (Copy Log)",
            command=self.copy_log_to_clipboard,
            font=self.font_ui,
            width=165,
            height=28,
        ).grid(row=0, column=0, padx=4)

        ctk.CTkButton(
            ctrl_btns,
            text="🧹 ล้างหน้าจอบันทึก",
            command=self.clear_log,
            font=self.font_ui,
            width=130,
            height=28,
        ).grid(row=0, column=1, padx=4)

        self.progress_bar = ctk.CTkProgressBar(monitor, height=10)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=4)
        self.progress_bar.set(1.0)

        self.live_log_textbox = ctk.CTkTextbox(monitor, height=135, font=self.font_ui, wrap="word")
        self.live_log_textbox.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=12, pady=(2, 8))

        self.append_log(
            f"=== ยินดีต้อนรับสู่ {APP_NAME} v{APP_VERSION} ===\n"
            f"• โฟลเดอร์หลักของระบบ: {main_path}\n"
            f"• สถานะฮาร์ดแวร์: {hw_mgr.format_hardware_summary_th(guisettings.get('hardware_mode', 'auto_hybrid'))}\n"
            f"• คำแนะนำ: หากเพิ่งเริ่มต้นใช้งาน สามารถเปิดดูคู่มือภาษาไทยและตัวอย่างการกรอกข้อมูลได้ในแท็บที่ 7 หรือดูคำแนะนำด้านบนของทุกแท็บ"
        )

    def update_status_banner(self, text: str, level: str = "info", progress: float = None):
        color_map = {
            "info": ("🔵 สถานะระบบ: ", "#38BDF8"),
            "running": ("🟡 กำลังประมวลผล: ", "#F59E0B"),
            "success": ("🟢 สำเร็จ: ", "#10B981"),
            "warning": ("🟠 คำเตือน: ", "#FB923C"),
            "error": ("🔴 ข้อผิดพลาด: ", "#EF4444"),
        }
        prefix, color = color_map.get(level, ("🔵 สถานะระบบ: ", "#38BDF8"))
        self.status_banner_lbl.configure(text=prefix + text, text_color=color)
        if progress is not None:
            self.progress_bar.set(max(0.0, min(1.0, float(progress))))
        self.append_log(f"{prefix}{text}")

    def append_log(self, msg: str):
        print(msg)
        if hasattr(self, "live_log_textbox"):
            try:
                self.live_log_textbox.insert("end", msg + "\n")
                self.live_log_textbox.see("end")
            except Exception:
                pass

    def clear_log(self):
        if hasattr(self, "live_log_textbox"):
            self.live_log_textbox.delete("1.0", "end")

    def copy_log_to_clipboard(self):
        if hasattr(self, "live_log_textbox"):
            content = self.live_log_textbox.get("1.0", "end")
            self.clipboard_clear()
            self.clipboard_append(content)
            self.update_status_banner("คัดลอกข้อความบันทึกการทำงานทั้งหมดไปยังคลิปบอร์ดแล้ว", level="info")

    def toggle_fullscreen(self):
        self.is_fullscreen = not self.is_fullscreen
        self.attributes("-fullscreen", self.is_fullscreen)
        self.fs_btn.configure(text="🗗 ย่อหน้าต่าง (Esc)" if self.is_fullscreen else "🖥️ เต็มจอ (F11)")

    def exit_fullscreen(self):
        if self.is_fullscreen:
            self.is_fullscreen = False
            self.attributes("-fullscreen", False)
            self.fs_btn.configure(text="🖥️ เต็มจอ (F11)")

    def launch_quick_inference(self):
        qi_script = os.path.join(main_path, "quickinference.py")
        subprocess.Popen([sys.executable, qi_script], cwd=main_path)
        self.update_status_banner("เปิดหน้าต่างทดสอบเรนเดอร์เสียง (Quick Inference Studio) เรียบร้อยแล้ว", level="info")

    def launch_tensorboard(self):
        tb_bat = os.path.join(main_path, "launch_tensorboard.bat")
        if is_windows() and os.path.exists(tb_bat):
            subprocess.Popen(["cmd", "/c", "start", "", tb_bat], cwd=main_path)
        else:
            subprocess.Popen(["tensorboard", "--logdir=DiffSinger/checkpoints"], cwd=main_path)
        webbrowser.open_new("http://localhost:6006")
        self.update_status_banner("เปิดระบบกราฟ TensorBoard ที่ http://localhost:6006 เรียบร้อยแล้ว", level="info")

    def open_local_folder(self, folder_path: str):
        os.makedirs(folder_path, exist_ok=True)
        try:
            if is_windows():
                os.startfile(folder_path)
            elif is_macos():
                subprocess.Popen(["open", folder_path])
            else:
                subprocess.Popen(["xdg-open", folder_path])
        except Exception as e:
            self.append_log(f"โฟลเดอร์: {folder_path} ({e})")


global create_widgets
def create_widgets(app_instance):
    app_instance.create_widgets()


if __name__ == "__main__":
    app = App()
    app.mainloop()
