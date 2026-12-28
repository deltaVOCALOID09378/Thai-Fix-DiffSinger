# -*- coding: utf-8 -*-
# ==============================================================================
# File Name   : diffsinger_studio.py
# Version     : 2.0.0 (Unified Notification Hub, Color-Coded Console & Zero-Defect Edition)
# Location    : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\diffsinger_studio.py
# Function    : DiffSinger AI Voice Studio & OpenUtau Deployment Hub (Tkinter GUI)
# Credits     : Made And Checked By DELTA SYNTH & All Agentic AI
#               Original by DELTA SYNTH, OpenVPI DiffSinger & RVC-Project
# ==============================================================================
# 1. วัน/เดือน/ปี (Date)        : 09/12/2569 BE (09 December 2026 CE)
# 2. ชื่อไฟล์ที่ทำ (File Name)   : diffsinger_studio.py
# 3. ลำดับเวอร์ชัน (Version)    : 2.0.0
# 4. เครดิตผู้สร้าง (Credit)     : Made And Checked By DELTA SYNTH & All Agentic AI
#                               Original by DELTA SYNTH, OpenVPI DiffSinger & RVC-Project
# 5. ตำแหน่งที่จัดวางไฟล์ (Path)  : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\diffsinger_studio.py
# 6. รายละเอียดการแก้ไขงาน     :
#    - แก้ไขบั๊ก AttributeError ใน _FallbackLogger ที่ขาดเมธอด warning()
#    - เชื่อมต่อ DiffSingerNotificationHub และ detect_hardware_profile() จาก ds_notifier.py
#    - เพิ่มแถบสถานะการแจ้งเตือนล่าสุด (Live Alert Banner), ระบบแยกสีในคอนโซล และแจ้งเตือน Desktop Toast เมื่อจบงาน

import os
import sys
import yaml
import shutil
import signal
import zipfile
import webbrowser
import subprocess
import threading
import time
import uuid
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

# ตั้งค่าพาธมาตรฐาน
STUDIO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_ROOT.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(STUDIO_ROOT))

# เชื่อมต่อศูนย์กลางการแจ้งเตือน ds_notifier.py
try:
    from ds_notifier import (
        DiffSingerNotificationHub,
        detect_hardware_profile,
        get_isolated_python_executable,
        DS_LOG_FILE,
    )
except Exception:
    DS_LOG_FILE = PROJECT_ROOT / "logs" / "DiffSinger_System.log"

    def detect_hardware_profile():
        return {"device_label": "CPU Mode", "ort_providers": ["CPUExecutionProvider"]}

    def get_isolated_python_executable():
        rt = PROJECT_ROOT / "runtime" / "python.exe"
        return str(rt) if rt.exists() else sys.executable

    class DiffSingerNotificationHub:
        @classmethod
        def alert(cls, msg_th, msg_en="", level="info", component="DiffSinger", **kwargs):
            return f"[{level.upper()}] [{component}] {msg_th}"

        @classmethod
        def step(cls, step_no, total_steps, msg_th, msg_en="", component="DiffSinger", **kwargs):
            return f"[STEP {step_no}/{total_steps}] [{component}] {msg_th}"

        @classmethod
        def notify_job_outcome(cls, job_name, returncode, duration_sec=0.0, component="DiffSinger", log_path=""):
            return f"[JOB:{job_name}] code={returncode}"

        @classmethod
        def install_global_exception_hook(cls, component="DiffSinger"):
            pass

try:
    from tools.delta_logger import sys_logger
except Exception:
    try:
        from utils import PoliteLogger as sys_logger
    except Exception:
        class _FallbackLogger:
            @staticmethod
            def success(e, m): pass
            @staticmethod
            def warning(e, m): pass
            @staticmethod
            def error(e, m, cause="", solution=""): pass
            @staticmethod
            def progress(t, m): pass
            @staticmethod
            def info(e, m): pass
        sys_logger = _FallbackLogger()

# ค่าสีมาตรฐาน DELTA SYNTH UI (High Contrast A11y)
BG_COLOR = "#1A1A1A"
FG_COLOR = "#F0F0F0"
ACCENT_RED = "#CC2200"
ACCENT_HOVER = "#FF4422"
ACCENT_PRESSED = "#991100"
PANEL_BG = "#242424"
INPUT_BG = "#2D2D2D"
BORDER_COLOR = "#444444"
FONT_FAMILY = "Leelawadee UI"


class DiffSingerStudio(tk.Tk):
    def __init__(self):
        super().__init__()

        DiffSingerNotificationHub.install_global_exception_hook("DiffSingerStudio")
        self.hw_profile = detect_hardware_profile()

        self.title("DELTA SYNTH — DiffSinger Studio & OpenUtau Deployment Hub")
        self.geometry("1040x790")
        self.minsize(920, 680)
        self.configure(bg=BG_COLOR)

        self.active_train_process = None
        self.active_tb_process = None
        self.is_binarizing = False
        self.active_jobs = {}

        self._init_theme()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_theme(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=BG_COLOR, foreground=FG_COLOR, font=(FONT_FAMILY, 10))
        style.configure("TNotebook", background=BG_COLOR, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL_BG, foreground=FG_COLOR, padding=[14, 8], font=(FONT_FAMILY, 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", ACCENT_RED)], foreground=[("selected", "#FFFFFF")])

        style.configure("TFrame", background=BG_COLOR)
        style.configure("Panel.TFrame", background=PANEL_BG, relief="flat")
        style.configure("TLabel", background=BG_COLOR, foreground=FG_COLOR, font=(FONT_FAMILY, 10))
        style.configure("Header.TLabel", background=BG_COLOR, foreground=ACCENT_RED, font=(FONT_FAMILY, 14, "bold"))
        style.configure("SubHeader.TLabel", background=BG_COLOR, foreground="#CBD5E1", font=(FONT_FAMILY, 9))

        style.configure("Accent.TButton", background=ACCENT_RED, foreground="#FFFFFF", font=(FONT_FAMILY, 10, "bold"), borderwidth=0, padding=[12, 6])
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("pressed", ACCENT_PRESSED)])

        style.configure("Secondary.TButton", background="#333333", foreground="#F0F0F0", font=(FONT_FAMILY, 9), borderwidth=1, bordercolor=BORDER_COLOR, padding=[10, 5])
        style.map("Secondary.TButton", background=[("active", "#444444")])

        style.configure("TProgressbar", thickness=14, troughcolor=INPUT_BG, background=ACCENT_RED)

    def _build_ui(self):
        # แถบหัวเรื่องและสถานะฮาร์ดแวร์
        header_frame = ttk.Frame(self)
        header_frame.pack(fill="x", padx=16, pady=(12, 6))

        top_row = ttk.Frame(header_frame)
        top_row.pack(fill="x")

        title_lbl = ttk.Label(top_row, text="⚡ DELTA SYNTH — DiffSinger AI Voice Studio", style="Header.TLabel")
        title_lbl.pack(side="left")

        hw_color = "#4ADE80" if (self.hw_profile.get("has_cuda") or self.hw_profile.get("has_dml")) else "#FBBF24"
        self.lbl_hw_badge = tk.Label(
            top_row,
            text=f"🖥️ {self.hw_profile.get('device_label', 'CPU Mode')}",
            bg=PANEL_BG,
            fg=hw_color,
            padx=10,
            pady=3,
            font=(FONT_FAMILY, 9, "bold"),
        )
        self.lbl_hw_badge.pack(side="right")

        sub_lbl = ttk.Label(
            header_frame,
            text="ระบบเตรียมข้อมูล เทรนโมเดล Acoustic/Variance และส่งออก ONNX สำหรับ OpenUtau | Made And Checked By DELTA SYNTH & All Agentic AI",
            style="SubHeader.TLabel",
        )
        sub_lbl.pack(anchor="w", pady=(2, 0))

        # แท็บหลักทั้ง 5 ส่วน
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=16, pady=8)

        self.tab_binarize = ttk.Frame(notebook)
        notebook.add(self.tab_binarize, text="🗂️ 1. เตรียมข้อมูล (Binarize)")
        self._build_binarize_tab(self.tab_binarize)

        self.tab_train = ttk.Frame(notebook)
        notebook.add(self.tab_train, text="🚀 2. เทรนโมเดล (Train Model)")
        self._build_train_tab(self.tab_train)

        self.tab_tb = ttk.Frame(notebook)
        notebook.add(self.tab_tb, text="📊 3. มอนิเตอร์กราฟ (TensorBoard)")
        self._build_tb_tab(self.tab_tb)

        self.tab_infer = ttk.Frame(notebook)
        notebook.add(self.tab_infer, text="🎵 4. ทดสอบเสียง (Inference)")
        self._build_infer_tab(self.tab_infer)

        self.tab_export = ttk.Frame(notebook)
        notebook.add(self.tab_export, text="📦 5. ส่งออก OpenUtau (ONNX Export)")
        self._build_export_tab(self.tab_export)

        # ส่วนล่าง: แถบแจ้งเตือนล่าสุด + คอนโซลแยกสีเรียลไทม์
        bottom_frame = ttk.Frame(self, style="Panel.TFrame")
        bottom_frame.pack(fill="x", padx=16, pady=(4, 12))

        banner_row = ttk.Frame(bottom_frame, style="Panel.TFrame")
        banner_row.pack(fill="x", padx=8, pady=(6, 2))

        lbl_log = ttk.Label(banner_row, text="📋 คอนโซลรายงานสถานะเรียลไทม์ (Live Console & Notification Feed):", background=PANEL_BG)
        lbl_log.pack(side="left")

        ttk.Button(banner_row, text="เปิดไฟล์ Log", style="Secondary.TButton", command=self._open_system_log).pack(side="right", padx=(4, 0))
        ttk.Button(banner_row, text="ล้างหน้าจอ", style="Secondary.TButton", command=self._clear_console).pack(side="right", padx=4)

        self.alert_banner = tk.Label(
            bottom_frame,
            text="ℹ️ พร้อมทำงาน — ระบบแจ้งเตือนสองภาษา (TH/EN) และ Desktop Toast เปิดใช้งานแล้ว",
            bg="#1E293B",
            fg="#38BDF8",
            anchor="w",
            padx=10,
            pady=4,
            font=(FONT_FAMILY, 9, "bold"),
        )
        self.alert_banner.pack(fill="x", padx=8, pady=(2, 4))

        self.log_text = tk.Text(
            bottom_frame,
            height=8,
            bg=INPUT_BG,
            fg=FG_COLOR,
            insertbackground=FG_COLOR,
            relief="flat",
            font=(FONT_FAMILY, 9),
        )
        self.log_text.pack(fill="x", padx=8, pady=(0, 8))

        # ตั้งค่าแท็กสีสำหรับระดับข้อความแจ้งเตือน
        self.log_text.tag_configure("INFO", foreground="#F0F0F0")
        self.log_text.tag_configure("SUCCESS", foreground="#4ADE80")
        self.log_text.tag_configure("WARNING", foreground="#FBBF24")
        self.log_text.tag_configure("ERROR", foreground="#F87171")
        self.log_text.tag_configure("STEP", foreground="#38BDF8")

        self.log("✅ DELTA SYNTH DiffSinger Studio พร้อมใช้งาน (DiffSinger Hub Initialized)", level="SUCCESS")

    def _clear_console(self):
        self.log_text.delete("1.0", tk.END)

    def _open_system_log(self):
        if Path(DS_LOG_FILE).exists():
            os.startfile(str(DS_LOG_FILE)) if os.name == "nt" else webbrowser.open(str(DS_LOG_FILE))
        else:
            messagebox.showinfo("Info", f"ยังไม่มีไฟล์ Log ที่: {DS_LOG_FILE}")

    def _update_alert_banner(self, text: str, level: str):
        palette = {
            "INFO": ("#1E293B", "#E2E8F0"),
            "SUCCESS": ("#143322", "#4ADE80"),
            "WARNING": ("#33260E", "#FBBF24"),
            "ERROR": ("#3B1515", "#F87171"),
            "STEP": ("#162A3A", "#38BDF8"),
        }
        bg_c, fg_c = palette.get(level, ("#1E293B", "#E2E8F0"))
        self.alert_banner.configure(text=text[:140], bg=bg_c, fg=fg_c)

    def log(self, msg: str, level: str = "INFO", desktop_toast: bool = False):
        """บันทึกสถานะลง GUI แยกสี พร้อมส่งต่อไปยัง DiffSingerNotificationHub และ DeltaLogger"""
        detected_level = level.upper()
        if "[ERR]" in msg or "❌" in msg or "traceback" in msg.lower() or "error:" in msg.lower():
            detected_level = "ERROR"
        elif "[WRN]" in msg or "⚠️" in msg or "warning" in msg.lower():
            detected_level = "WARNING"
        elif "[SUC]" in msg or "✅" in msg:
            detected_level = "SUCCESS"
        elif "[STP]" in msg or "⏳" in msg:
            detected_level = "STEP"

        self.log_text.insert(tk.END, msg + "\n", detected_level)
        self.log_text.see(tk.END)

        if detected_level in ("SUCCESS", "WARNING", "ERROR", "STEP") or desktop_toast:
            self._update_alert_banner(msg, detected_level)

        if detected_level == "WARNING":
            sys_logger.warning("DiffSinger Studio Event", msg)
            DiffSingerNotificationHub.alert(msg, level="warning", component="DiffSingerStudio", desktop_toast=desktop_toast)
        elif detected_level == "ERROR":
            sys_logger.error(
                "DiffSinger Studio Event",
                msg,
                cause="กระบวนการขัดข้อง หรือมีปัญหาในไฟล์ Config / ชุดข้อมูล",
                solution="โปรดตรวจสอบการตั้งค่า หรือดูรายละเอียดใน DiffSinger_System.log",
            )
            DiffSingerNotificationHub.alert(msg, level="error", component="DiffSingerStudio", desktop_toast=desktop_toast)
        elif detected_level == "SUCCESS":
            sys_logger.success("DiffSinger Studio Event", msg)
            DiffSingerNotificationHub.alert(msg, level="success", component="DiffSingerStudio", desktop_toast=desktop_toast)
        elif detected_level == "STEP":
            sys_logger.progress("DiffSinger Task", msg)
        else:
            sys_logger.info("DiffSinger Studio Event", msg)

    def _get_python_cmd(self) -> str:
        return get_isolated_python_executable()

    def _start_detached_job(self, job_name: str, command: list[str], cwd: Path):
        session_id = f"{job_name}-{uuid.uuid4().hex}"
        session_dir = PROJECT_ROOT / "TEMP" / "sessions" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        log_path = session_dir / "command.log"
        py = self._get_python_cmd()

        clean_cmd = list(command)
        if not clean_cmd or not clean_cmd[0].lower().endswith(("python.exe", "python")):
            clean_cmd.insert(0, py)

        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUTF8"] = "1"
        environment["PYTHONUNBUFFERED"] = "1"
        environment["ORT_DIRECTML_DEVICE_ID"] = "0"
        environment["OMP_NUM_THREADS"] = str(max(1, os.cpu_count() or 2))
        environment["MKL_NUM_THREADS"] = str(max(1, os.cpu_count() or 2))
        environment["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + str(STUDIO_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")

        process_options = {"start_new_session": os.name != "nt"}
        if os.name == "nt":
            process_options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP

        with log_path.open("a", encoding="utf-8", newline="\n") as log_file:
            process = subprocess.Popen(
                clean_cmd,
                cwd=str(cwd or STUDIO_ROOT),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                **process_options,
            )
        self.active_jobs[job_name] = {
            "process": process,
            "log_path": log_path,
            "offset": 0,
            "start_ts": time.time(),
        }
        self.after(100, lambda: self._poll_detached_job(job_name))
        return process, session_dir

    def _poll_detached_job(self, job_name: str):
        job = self.active_jobs.get(job_name)
        if job is None:
            return
        log_path = job["log_path"]
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
                log_file.seek(job["offset"])
                for line in log_file:
                    text = line.strip()
                    if text:
                        self.log(text)
                job["offset"] = log_file.tell()
        except (OSError, UnicodeError):
            self.log(f"[ERROR] Unable to read job log: {log_path}", level="ERROR")

        process = job["process"]
        if process.poll() is None:
            self.after(250, lambda: self._poll_detached_job(job_name))
            return

        elapsed = time.time() - job.get("start_ts", time.time())
        ret_code = process.returncode
        self.active_jobs.pop(job_name, None)

        summary_msg = DiffSingerNotificationHub.notify_job_outcome(
            job_name=job_name,
            returncode=ret_code,
            duration_sec=elapsed,
            component="DiffSingerStudio",
            log_path=str(log_path),
        )
        self.log(summary_msg, level="SUCCESS" if ret_code == 0 else "ERROR")

        if job_name == "binarize":
            self.is_binarizing = False
            self.btn_run_bin.config(state="normal")
        elif job_name == "train":
            self.active_train_process = None
            self.btn_start_train.config(state="normal")

    @staticmethod
    def _terminate_process_tree(process) -> None:
        if process is None or process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/t", "/f", "/pid", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                process.terminate()
            except (OSError, ProcessLookupError):
                return

    # -------------------------------------------------------------
    # Tab 1: Dataset & Binarization
    # -------------------------------------------------------------
    def _build_binarize_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="การแปลงข้อมูลเสียงและสัทอักษรเป็นชุดข้อมูลไบนารี (Dataset Binarization):", font=(FONT_FAMILY, 10, "bold")).pack(anchor="w", pady=(0, 6))

        row_type = ttk.Frame(frame)
        row_type.pack(fill="x", pady=4)
        ttk.Label(row_type, text="ประเภทโมเดลที่ต้องการสร้างข้อมูล:", width=28).pack(side="left")
        self.combo_bin_type = ttk.Combobox(row_type, values=["Acoustic Model (โมเดลเสียงหลัก)", "Variance Model (โมเดลพิทช์และความสั่น)"], width=35, state="readonly")
        self.combo_bin_type.set("Acoustic Model (โมเดลเสียงหลัก)")
        self.combo_bin_type.pack(side="left", padx=6)

        row_cfg = ttk.Frame(frame)
        row_cfg.pack(fill="x", pady=4)
        ttk.Label(row_cfg, text="ไฟล์ตั้งค่าการเทรน (Config YAML):", width=28).pack(side="left")
        self.entry_bin_cfg = tk.Entry(row_cfg, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_bin_cfg.insert(0, str(STUDIO_ROOT / "configs" / "acoustic.yaml"))
        self.entry_bin_cfg.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row_cfg, text="เลือกไฟล์...", style="Secondary.TButton", command=lambda: self._browse_file(self.entry_bin_cfg, [("YAML Config", "*.yaml")])).pack(side="left")

        row_dict = ttk.Frame(frame)
        row_dict.pack(fill="x", pady=4)
        ttk.Label(row_dict, text="พจนานุกรมสัทอักษร (Phoneme Dict):", width=28).pack(side="left")
        self.entry_bin_dict = tk.Entry(row_dict, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        default_dict = str(STUDIO_ROOT / "dictionaries" / "opencpop-extension.txt")
        self.entry_bin_dict.insert(0, default_dict)
        self.entry_bin_dict.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row_dict, text="เลือกไฟล์...", style="Secondary.TButton", command=lambda: self._browse_file(self.entry_bin_dict, [("Dictionary", "*.txt")])).pack(side="left")

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill="x", pady=16)

        self.btn_run_bin = ttk.Button(btn_frame, text="▶️ เริ่มการ Binarize ข้อมูล (Start Binarization)", style="Accent.TButton", command=self._start_binarization)
        self.btn_run_bin.pack(side="left", padx=6)

    def _start_binarization(self):
        if self.is_binarizing:
            return

        cfg_path = self.entry_bin_cfg.get().strip()
        if not os.path.exists(cfg_path):
            self.log(f"❌ ไม่พบไฟล์ Config: {cfg_path}", level="ERROR", desktop_toast=True)
            messagebox.showerror("Error", f"ไม่พบไฟล์ Config: {cfg_path}")
            return

        self.is_binarizing = True
        self.btn_run_bin.config(state="disabled")
        self.log(f"⏳ เริ่มต้น Binarization ด้วยไฟล์ Config: {Path(cfg_path).name}", level="STEP")
        try:
            py = self._get_python_cmd()
            command = [py, str(STUDIO_ROOT / "scripts" / "binarize.py"), "--config", cfg_path]
            self._start_detached_job("binarize", command, STUDIO_ROOT)
        except (OSError, ValueError):
            self.is_binarizing = False
            self.btn_run_bin.config(state="normal")
            self.log(f"❌ Unable to start binarization: {traceback.format_exc()}", level="ERROR", desktop_toast=True)

    # -------------------------------------------------------------
    # Tab 2: Training Center
    # -------------------------------------------------------------
    def _build_train_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="ศูนย์ควบคุมการเทรนโมเดล (DiffSinger Training Center):", font=(FONT_FAMILY, 10, "bold")).pack(anchor="w", pady=(0, 6))

        row1 = ttk.Frame(frame)
        row1.pack(fill="x", pady=4)
        ttk.Label(row1, text="ประเภทโมเดลที่ต้องการเทรน:", width=28).pack(side="left")
        self.combo_train_type = ttk.Combobox(row1, values=["Acoustic Model (โมเดลเสียงหลัก)", "Variance Model (โมเดลพิทช์/ความสั่น)"], width=35, state="readonly")
        self.combo_train_type.set("Acoustic Model (โมเดลเสียงหลัก)")
        self.combo_train_type.pack(side="left", padx=6)

        row2 = ttk.Frame(frame)
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="ชื่อการทดลอง (Experiment Name):", width=28).pack(side="left")
        self.entry_exp_name = tk.Entry(row2, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_exp_name.insert(0, "my_diffsinger_voice")
        self.entry_exp_name.pack(side="left", fill="x", expand=True, padx=6)

        row3 = ttk.Frame(frame)
        row3.pack(fill="x", pady=4)
        ttk.Label(row3, text="ไฟล์ตั้งค่า (Config File):", width=28).pack(side="left")
        self.entry_train_cfg = tk.Entry(row3, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_train_cfg.insert(0, str(STUDIO_ROOT / "configs" / "acoustic.yaml"))
        self.entry_train_cfg.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row3, text="เลือกไฟล์...", style="Secondary.TButton", command=lambda: self._browse_file(self.entry_train_cfg, [("YAML Config", "*.yaml")])).pack(side="left")

        row_switches = ttk.Frame(frame)
        row_switches.pack(fill="x", pady=6)
        self.var_reset_train = tk.BooleanVar(value=False)
        chk_reset = tk.Checkbutton(row_switches, text="เริ่มเทรนใหม่ตั้งแต่ก้าวแรก (--reset)", variable=self.var_reset_train, bg=BG_COLOR, fg=FG_COLOR, selectcolor=INPUT_BG)
        chk_reset.pack(side="left", padx=(0, 16))

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=14)

        self.btn_start_train = ttk.Button(btn_row, text="▶️ เริ่มการเทรน (Start Training)", style="Accent.TButton", command=self._start_training)
        self.btn_start_train.pack(side="left", padx=6)

        self.btn_stop_train = ttk.Button(btn_row, text="🛑 หยุดการเทรน (Stop Training)", style="Secondary.TButton", command=self._stop_training)
        self.btn_stop_train.pack(side="left", padx=6)

    def _start_training(self):
        if self.active_train_process is not None:
            messagebox.showinfo("Info", "การเทรนกำลังดำเนินอยู่แล้ว")
            return

        cfg = self.entry_train_cfg.get().strip()
        exp = self.entry_exp_name.get().strip()
        reset = self.var_reset_train.get()

        if not os.path.exists(cfg):
            self.log(f"❌ ไม่พบไฟล์ Config: {cfg}", level="ERROR", desktop_toast=True)
            messagebox.showerror("Error", "ไม่พบไฟล์ Config")
            return
        if not exp:
            self.log("⚠️ กรุณาระบุ Experiment Name ก่อนเริ่มเทรน", level="WARNING")
            messagebox.showerror("Error", "กรุณาระบุ Experiment Name")
            return

        self.log(f"⏳ เริ่มต้นกระบวนการเทรน Exp: {exp}...", level="STEP")
        self.btn_start_train.config(state="disabled")
        py = self._get_python_cmd()
        command = [py, str(STUDIO_ROOT / "scripts" / "train.py"), "--config", cfg, "--exp_name", exp]
        if reset:
            command.append("--reset")
        try:
            self.active_train_process, session_dir = self._start_detached_job("train", command, STUDIO_ROOT)
            self.log(f"[INFO] Training session log: {session_dir / 'command.log'}")
        except (OSError, ValueError):
            self.active_train_process = None
            self.btn_start_train.config(state="normal")
            self.log(f"❌ Unable to start training: {traceback.format_exc()}", level="ERROR", desktop_toast=True)

    def _stop_training(self):
        if self.active_train_process:
            self.log("⚠️ ส่งคำสั่งหยุดการเทรนเรียบร้อยแล้ว (Training stopped by user)", level="WARNING")
            self._terminate_process_tree(self.active_train_process)
            self.active_train_process = None
            self.active_jobs.pop("train", None)
            self.btn_start_train.config(state="normal")

    # -------------------------------------------------------------
    # Tab 3: TensorBoard
    # -------------------------------------------------------------
    def _build_tb_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="กระดานแสดงกราฟค่า Loss และสถิติการเทรน (TensorBoard Monitoring):", font=(FONT_FAMILY, 10, "bold")).pack(anchor="w", pady=(0, 8))

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="โฟลเดอร์ Checkpoints:", width=24).pack(side="left")
        self.entry_tb_dir = tk.Entry(row, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_tb_dir.insert(0, str(STUDIO_ROOT / "checkpoints"))
        self.entry_tb_dir.pack(side="left", fill="x", expand=True, padx=6)

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=14)

        ttk.Button(btn_row, text="🌐 เปิด TensorBoard บนเบราว์เซอร์ (Launch TensorBoard)", style="Accent.TButton", command=self._launch_tensorboard).pack(side="left", padx=6)
        ttk.Button(btn_row, text="🛑 ปิด TensorBoard (Stop TensorBoard)", style="Secondary.TButton", command=self._stop_tensorboard).pack(side="left", padx=6)

    def _launch_tensorboard(self):
        if self.active_tb_process is not None:
            webbrowser.open("http://localhost:6006")
            return

        tb_dir = self.entry_tb_dir.get().strip()
        py = self._get_python_cmd()

        cmd = [py, "-m", "tensorboard.main", "--logdir", tb_dir, "--port", "6006"]
        try:
            self.active_tb_process = subprocess.Popen(cmd, cwd=str(STUDIO_ROOT))
            self.log("✅ เปิด TensorBoard สำเร็จที่: http://localhost:6006", level="SUCCESS")
            threading.Timer(2.0, lambda: webbrowser.open("http://localhost:6006")).start()
        except Exception as e:
            self.log(f"❌ ไม่สามารถเปิด TensorBoard ได้: {e}", level="ERROR", desktop_toast=True)

    def _stop_tensorboard(self):
        if self.active_tb_process:
            self.active_tb_process.terminate()
            self.active_tb_process = None
            self.log("✅ ปิด TensorBoard เรียบร้อยแล้ว", level="SUCCESS")

    # -------------------------------------------------------------
    # Tab 4: Inference Testing
    # -------------------------------------------------------------
    def _build_infer_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="ทดสอบการร้องเพลงและสร้างไฟล์เสียงด้วยโมเดล DiffSinger (Inference):", font=(FONT_FAMILY, 10, "bold")).pack(anchor="w", pady=(0, 6))

        row_m = ttk.Frame(frame)
        row_m.pack(fill="x", pady=4)
        ttk.Label(row_m, text="โมเดลที่ต้องการทดสอบ:", width=28).pack(side="left")
        self.combo_infer_mode = ttk.Combobox(row_m, values=["acoustic (โมเดลเสียงหลัก)", "variance (โมเดลพิทช์)"], width=24, state="readonly")
        self.combo_infer_mode.set("acoustic (โมเดลเสียงหลัก)")
        self.combo_infer_mode.pack(side="left", padx=6)

        row_ds = ttk.Frame(frame)
        row_ds.pack(fill="x", pady=4)
        ttk.Label(row_ds, text="ไฟล์โน้ตเพลง DiffSinger (.ds):", width=28).pack(side="left")
        self.entry_infer_ds = tk.Entry(row_ds, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        default_ds = str(STUDIO_ROOT / "samples" / "03_撒娇八连.ds")
        self.entry_infer_ds.insert(0, default_ds)
        self.entry_infer_ds.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row_ds, text="เลือกไฟล์...", style="Secondary.TButton", command=lambda: self._browse_file(self.entry_infer_ds, [("DiffSinger Score", "*.ds")])).pack(side="left")

        row_exp = ttk.Frame(frame)
        row_exp.pack(fill="x", pady=4)
        ttk.Label(row_exp, text="ชื่อการทดลอง (Exp Name):", width=28).pack(side="left")
        self.entry_infer_exp = tk.Entry(row_exp, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_infer_exp.insert(0, "my_diffsinger_voice")
        self.entry_infer_exp.pack(side="left", fill="x", expand=True, padx=6)

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=14)
        ttk.Button(btn_row, text="▶️ สังเคราะห์เสียงทดสอบ (Run Inference)", style="Accent.TButton", command=self._run_inference).pack(side="left", padx=6)

    def _run_inference(self):
        ds = self.entry_infer_ds.get().strip()
        exp = self.entry_infer_exp.get().strip()
        mode = "acoustic" if "acoustic" in self.combo_infer_mode.get() else "variance"

        if not os.path.exists(ds):
            self.log(f"❌ ไม่พบไฟล์ .ds: {ds}", level="ERROR", desktop_toast=True)
            messagebox.showerror("Error", f"ไม่พบไฟล์ .ds: {ds}")
            return
        if not exp:
            self.log("⚠️ กรุณาระบุ Experiment Name", level="WARNING")
            messagebox.showerror("Error", "กรุณาระบุ Experiment Name")
            return

        self.log(f"⏳ เริ่มต้นสังเคราะห์เสียงจาก: {Path(ds).name}...", level="STEP")
        py = self._get_python_cmd()
        command = [py, str(STUDIO_ROOT / "scripts" / "infer.py"), mode, ds, "--exp", exp]
        try:
            _, session_dir = self._start_detached_job("inference", command, STUDIO_ROOT)
            self.log(f"[INFO] Inference session log: {session_dir / 'command.log'}")
        except (OSError, ValueError):
            self.log(f"❌ Unable to start inference: {traceback.format_exc()}", level="ERROR", desktop_toast=True)

    # -------------------------------------------------------------
    # Tab 5: ONNX Export & OpenUtau Packager
    # -------------------------------------------------------------
    def _build_export_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="ส่งออกโมเดลเป็น ONNX และสร้างแพ็กเกจคลังเสียง OpenUtau (.uar / .zip):", font=(FONT_FAMILY, 10, "bold")).pack(anchor="w", pady=(0, 6))

        row1 = ttk.Frame(frame)
        row1.pack(fill="x", pady=4)
        ttk.Label(row1, text="การทดลอง Acoustic Exp:", width=28).pack(side="left")
        self.entry_exp_acoustic = tk.Entry(row1, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_exp_acoustic.insert(0, "my_diffsinger_voice")
        self.entry_exp_acoustic.pack(side="left", fill="x", expand=True, padx=6)

        row2 = ttk.Frame(frame)
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="โฟลเดอร์สำหรับ OpenUtau VB:", width=28).pack(side="left")
        self.entry_export_out = tk.Entry(row2, bg=INPUT_BG, fg=FG_COLOR, insertbackground=FG_COLOR)
        self.entry_export_out.insert(0, str(STUDIO_ROOT / "export" / "OpenUtau_Voicebank"))
        self.entry_export_out.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row2, text="เลือกโฟลเดอร์...", style="Secondary.TButton", command=lambda: self._browse_dir(self.entry_export_out)).pack(side="left")

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=14)

        ttk.Button(btn_row, text="⚡ 1-Click ส่งออกโมเดลและสร้างแพ็กเกจ OpenUtau (Export & Package)", style="Accent.TButton", command=self._export_and_package).pack(side="left", padx=6)

    def _export_and_package(self):
        exp_ac = self.entry_exp_acoustic.get().strip()
        out_dir = Path(self.entry_export_out.get().strip())
        if not exp_ac:
            self.log("⚠️ กรุณาระบุ Acoustic Experiment Name", level="WARNING")
            messagebox.showerror("Error", "กรุณาระบุ Acoustic Experiment Name")
            return
        if not str(out_dir):
            self.log("⚠️ กรุณาระบุ Output Directory", level="WARNING")
            messagebox.showerror("Error", "กรุณาระบุ Output Directory")
            return
        out_dir.mkdir(parents=True, exist_ok=True)

        self.log(f"⏳ เริ่มต้นส่งออกโมเดล ONNX สำหรับ OpenUtau: {exp_ac}", level="STEP")
        py = self._get_python_cmd()
        export_script = STUDIO_ROOT / "scripts" / "export.py"
        command = [
            py,
            str(export_script),
            "acoustic",
            "--exp",
            exp_ac,
            "--out",
            str(out_dir),
        ]
        try:
            _, session_dir = self._start_detached_job("export", command, STUDIO_ROOT)
            self.log(f"[INFO] Export session log: {session_dir / 'command.log'}")
        except (OSError, ValueError):
            self.log(f"❌ Unable to start export: {traceback.format_exc()}", level="ERROR", desktop_toast=True)

    # -------------------------------------------------------------
    # Helper Callbacks
    # -------------------------------------------------------------
    def _browse_dir(self, entry_widget):
        d = filedialog.askdirectory(initialdir=str(STUDIO_ROOT))
        if d:
            entry_widget.delete(0, "end")
            entry_widget.insert(0, d)

    def _browse_file(self, entry_widget, filetypes):
        f = filedialog.askopenfilename(initialdir=str(STUDIO_ROOT), filetypes=filetypes)
        if f:
            entry_widget.delete(0, "end")
            entry_widget.insert(0, f)

    def _on_close(self):
        if self.active_jobs:
            self.log("[INFO] GUI closed; detached jobs continue in their private sessions.")
        self._stop_tensorboard()
        self.destroy()


def main():
    app = DiffSingerStudio()
    app.mainloop()


if __name__ == "__main__":
    main()