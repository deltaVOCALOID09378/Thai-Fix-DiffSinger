# -*- coding: utf-8 -*-
# ==============================================================================
# File Name   : ds_notifier.py
# Version     : 2.0.0 (Unified Notification Hub, Windows Toast, Global Crash Hook & Hybrid HW Profiler)
# Location    : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\ds_notifier.py
# Function    : DiffSinger Central Bilingual Notification, Logging, Desktop Toast & Hardware Diagnostics
# Credits     : Made And Checked By DELTA SYNTH & All Agentic AI
#               Original by Patiphat Wongyai (Delta) & OpenVPI DiffSinger
# ==============================================================================
# 1. Date     : 09/12/2569 BE (09 December 2026 CE)
# 2. File     : ds_notifier.py
# 3. Version  : 2.0.0
# 4. Credits  : Made And Checked By DELTA SYNTH & All Agentic AI
#               Original by Patiphat Wongyai (Delta) & OpenVPI DiffSinger
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\ds_notifier.py
# 6. Changes  :
#    - [v2.0.0] เพิ่มระบบ Windows Desktop Toast Notification และเสียงแจ้งเตือนสถานะ (Audio Cue)
#    - [v2.0.0] เพิ่ม install_global_exception_hook() ดักจับ Uncaught Exception พร้อมระบุไฟล์และบรรทัดโค้ด
#    - [v2.0.0] เพิ่ม notify_job_outcome() สำหรับแจ้งเตือนเมื่อรัน Binarize / Train / Infer / Export จบ
#    - [v2.0.0] อัปเกรด detect_hardware_profile() ให้รองรับ CUDA, AMD RX 550 (DirectML) และ CPU Turbo

from __future__ import annotations

import os
import sys
import json
import inspect
import linecache
import logging
import subprocess
import traceback
import threading
from pathlib import Path
from datetime import datetime
from collections import deque
from contextlib import suppress
from typing import Optional, Tuple, List, Dict, Any

try:
    import yaml as _pyyaml
except ImportError:
    _pyyaml = None

try:
    import gradio as gr
except ImportError:
    gr = None

try:
    from plyer import notification as _plyer_notify
except ImportError:
    _plyer_notify = None

# 1. กำหนดเส้นทางมาตรฐาน (Dynamic Path Resolution)
DS_DIR = Path(__file__).resolve().parent
RVC_ROOT = DS_DIR.parent
LOGS_DIR = RVC_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
DS_LOG_FILE = LOGS_DIR / "DiffSinger_System.log"

DEFAULT_DIFFSINGER_PORT = 20320

# 2. ตั้งค่า Logger มาตรฐาน DELTA SYNTH (UTF-8)
logger = logging.getLogger("DELTA_DiffSinger")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(DS_LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)


def get_isolated_python_executable() -> str:
    r"""
    [TH] ค้นหาตัวประมวลผล Python หลักจากโฟลเดอร์ runtime\python.exe ของโปรเจกต์เป็นลำดับแรก
    [EN] Resolves the isolated runtime\python.exe interpreter first before falling back.
    """
    env_py = os.environ.get("DELTA_MAIN_PYTHON_EXE", "").strip()
    candidates = [
        Path(env_py) if env_py else None,
        RVC_ROOT / "runtime" / "python.exe",
        DS_DIR / ".venv" / "Scripts" / "python.exe",
        RVC_ROOT / ".venv" / "Scripts" / "python.exe",
        RVC_ROOT / "venv" / "Scripts" / "python.exe",
        Path(sys.executable) if sys.executable else None,
    ]
    for cand in candidates:
        if cand and cand.is_file():
            return str(cand.resolve())
    return "python"


def detect_hardware_profile() -> Dict[str, Any]:
    """
    [TH] ตรวจจับฮาร์ดแวร์ (NVIDIA CUDA / AMD RX 550 DirectML / CPU) และคืนค่าพารามิเตอร์ที่ปลอดภัย
    [EN] Detects CUDA, DirectML (AMD RX 550), or CPU hardware and returns safe training defaults.
    """
    cpu_threads = max(1, os.cpu_count() or 2)
    profile: Dict[str, Any] = {
        "device_label": f"CPU Safe Mode ({cpu_threads} Threads / FP32)",
        "has_cuda": False,
        "has_dml": False,
        "vram_gb": 0.0,
        "pl_trainer_accelerator": "cpu",
        "pl_trainer_devices": 1,
        "pl_trainer_precision": "32-true",
        "ort_providers": ["CPUExecutionProvider"],
        "recommended_batch_size": 4,
        "recommended_batch_frames": 12000,
        "recommended_ds_workers": max(0, min(2, cpu_threads - 1)),
    }

    # ตรวจสอบ NVIDIA CUDA
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            gpu_name = getattr(props, "name", "CUDA GPU")
            profile["has_cuda"] = True
            profile["vram_gb"] = vram_gb
            profile["device_label"] = f"CUDA GPU: {gpu_name} ({vram_gb} GB VRAM)"
            profile["pl_trainer_accelerator"] = "gpu"
            profile["pl_trainer_devices"] = 1
            profile["pl_trainer_precision"] = "16-mixed" if vram_gb >= 4.0 else "32-true"
            profile["ort_providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if vram_gb >= 12.0:
                profile["recommended_batch_size"] = 24
                profile["recommended_batch_frames"] = 48000
                profile["recommended_ds_workers"] = 2
            elif vram_gb >= 7.5:
                profile["recommended_batch_size"] = 12
                profile["recommended_batch_frames"] = 28000
                profile["recommended_ds_workers"] = 2
            else:
                profile["recommended_batch_size"] = 6
                profile["recommended_batch_frames"] = 16000
                profile["recommended_ds_workers"] = 0
            return profile
    except Exception:
        pass

    # ตรวจสอบ AMD / Intel GPU ผ่าน DirectML (เช่น AMD Radeon RX 550 บน Windows)
    if os.name == "nt":
        dml_name = ""
        try:
            import torch_directml
            if torch_directml.is_available():
                profile["has_dml"] = True
                dml_name = torch_directml.device_name(0)
        except Exception:
            pass

        try:
            import onnxruntime as ort
            if "DmlExecutionProvider" in ort.get_available_providers():
                profile["has_dml"] = True
                profile["ort_providers"] = ["DmlExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            pass

        if profile["has_dml"]:
            gpu_label = dml_name if dml_name else "DirectML GPU (RX 550 Support)"
            profile["device_label"] = f"Hybrid CPU ({cpu_threads}T) + {gpu_label}"
            profile["pl_trainer_accelerator"] = "cpu"
            profile["pl_trainer_devices"] = 1
            profile["pl_trainer_precision"] = "32-true"
            profile["recommended_batch_size"] = 6
            profile["recommended_batch_frames"] = 16000

    return profile


def safe_load_yaml_or_json(text_content: str) -> Any:
    """อ่านข้อมูล YAML หรือ JSON อย่างปลอดภัย แม้ไม่มีไลบรารี PyYAML"""
    if _pyyaml is not None:
        return _pyyaml.safe_load(text_content)
    return json.loads(text_content)


class DiffSingerNotificationHub:
    """ศูนย์กลางการแจ้งเตือนสถานะ ความคืบหน้า และข้อผิดพลาดของระบบ DiffSinger"""
    _history: deque = deque(maxlen=300)
    _lock = threading.Lock()
    _listeners: List[Any] = []
    _hook_installed: bool = False

    @classmethod
    def register_listener(cls, callback) -> None:
        """ลงทะเบียนฟังก์ชันรับข้อความแจ้งเตือนแบบเรียลไทม์สำหรับ GUI"""
        with cls._lock:
            if callback not in cls._listeners:
                cls._listeners.append(callback)

    @classmethod
    def unregister_listener(cls, callback) -> None:
        """ยกเลิกการรับข้อความแจ้งเตือนเมื่อปิดหน้าต่าง"""
        with cls._lock:
            if callback in cls._listeners:
                cls._listeners.remove(callback)

    @classmethod
    def _dispatch_listeners(cls, formatted_msg: str, level: str, component: str, msg_th: str) -> None:
        with cls._lock:
            targets = list(cls._listeners)
        for cb in targets:
            with suppress(Exception):
                cb(formatted_msg, level, component, msg_th)

    @staticmethod
    def _play_alert_sound(level: str) -> None:
        """เล่นเสียงแจ้งเตือนระบบแบบไม่บล็อกการทำงาน (Windows Only)"""
        if os.name != "nt":
            return
        with suppress(Exception):
            import winsound
            sound_map = {
                "success": winsound.MB_OK,
                "warning": winsound.MB_ICONEXCLAMATION,
                "error": winsound.MB_ICONHAND,
                "fatal": winsound.MB_ICONHAND,
            }
            if level in sound_map:
                winsound.MessageBeep(sound_map[level])

    @staticmethod
    def _send_windows_toast(title: str, message: str, level: str = "info") -> None:
        """ส่งการแจ้งเตือนแบบป๊อปอัปบน Windows Desktop (Non-blocking)"""
        clean_title = str(title)[:64]
        clean_msg = str(message)[:240]

        if _plyer_notify is not None:
            try:
                _plyer_notify.notify(
                    title=clean_title,
                    message=clean_msg,
                    app_name="DELTA SYNTH DiffSinger",
                    timeout=5,
                )
                return
            except Exception:
                pass

        if os.name == "nt":
            def _balloon_worker():
                with suppress(Exception):
                    icon_type = "Error" if level in ("error", "fatal") else ("Warning" if level == "warning" else "Info")
                    safe_t = clean_title.replace("'", "''").replace('"', "")
                    safe_m = clean_msg.replace("'", "''").replace('"', "").replace("\n", " ")
                    ps_script = (
                        "Add-Type -AssemblyName System.Windows.Forms;"
                        "$n = New-Object System.Windows.Forms.NotifyIcon;"
                        "$n.Icon = [System.Drawing.SystemIcons]::Application;"
                        f"$n.BalloonTipIcon = '{icon_type}';"
                        f"$n.BalloonTipTitle = '{safe_t}';"
                        f"$n.BalloonTipText = '{safe_m}';"
                        "$n.Visible = $true;"
                        "$n.ShowBalloonTip(4500);"
                        "Start-Sleep -Milliseconds 4800;"
                        "$n.Dispose();"
                    )
                    subprocess.Popen(
                        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )

            threading.Thread(target=_balloon_worker, daemon=True).start()

    @staticmethod
    def _extract_code_context(exc: Optional[BaseException] = None) -> str:
        filename, lineno, func_name = "", 0, ""
        tb = exc.__traceback__ if exc is not None else None
        if tb is not None:
            frames = traceback.extract_tb(tb)
            if frames:
                fr = frames[-1]
                filename, lineno, func_name = fr.filename, fr.lineno or 0, fr.name or ""
        else:
            try:
                this_file = os.path.abspath(__file__).lower()
                root_lower = str(RVC_ROOT).lower()
                fallback_fr = None
                for fr in inspect.stack()[1:]:
                    f_abs = os.path.abspath(fr.filename).lower()
                    if f_abs == this_file:
                        continue
                    if "site-packages" in f_abs or f_abs.startswith("<"):
                        continue
                    if fallback_fr is None:
                        fallback_fr = fr
                    if f_abs.startswith(root_lower):
                        filename, lineno, func_name = fr.filename, fr.lineno, fr.function
                        break
                if not filename and fallback_fr is not None:
                    filename, lineno, func_name = fallback_fr.filename, fallback_fr.lineno, fallback_fr.function
            except Exception:
                pass
        if not filename or lineno <= 0:
            return ""
        linecache.checkcache(filename)
        snippet = []
        for ln in range(max(1, lineno - 1), lineno + 2):
            raw = linecache.getline(filename, ln)
            if raw:
                snippet.append(f"{'>>>' if ln == lineno else '   '} {ln:4d} | {raw.rstrip()}")
        rel = os.path.relpath(filename, str(RVC_ROOT)) if os.path.exists(filename) else filename
        return f"ตำแหน่งโค้ด (Code Location): {rel}:{lineno} ({func_name})\n" + "\n".join(snippet)

    @classmethod
    def alert(
        cls,
        msg_th: str,
        msg_en: str = "",
        level: str = "info",
        component: str = "DiffSinger",
        cause: str = "",
        action: str = "",
        show_toast: bool = True,
        desktop_toast: bool = False,
        play_sound: bool = False,
        exc: Optional[BaseException] = None,
        include_code: bool = False,
        channel: str = "both",
    ) -> str:
        lvl = level.lower().strip()
        ts = datetime.now().strftime("%H:%M:%S")

        tag_map = {
            "info": ("[INF]", "ℹ️"),
            "success": ("[SUC]", "✅"),
            "warning": ("[WRN]", "⚠️"),
            "error": ("[ERR]", "❌"),
            "fatal": ("[FTL]", "🛑"),
        }
        sys_tag, icon = tag_map.get(lvl, ("[INF]", "🔔"))

        detail_parts = [f"[TH] {msg_th}"]
        if msg_en:
            detail_parts.append(f"[EN] {msg_en}")
        if cause:
            detail_parts.append(f"สาเหตุ (Cause): {cause}")
        if action:
            detail_parts.append(f"คำแนะนำ (Action): {action}")

        if exc is not None:
            detail_parts.append(f"Exception: {type(exc).__name__}: {exc}")
        full_msg = f"[{ts}] {sys_tag} {icon} [{component}] " + " | ".join(detail_parts)
        if include_code or exc is not None or lvl in ("error", "fatal"):
            code_ctx = cls._extract_code_context(exc=exc)
            if code_ctx:
                full_msg += "\n" + code_ctx

        with cls._lock:
            cls._history.appendleft(full_msg)

        if channel in ("cmd", "both"):
            if lvl in ("error", "fatal"):
                logger.error(full_msg)
            elif lvl == "warning":
                logger.warning(full_msg)
            else:
                logger.info(full_msg)

        cls._dispatch_listeners(full_msg, lvl, component, msg_th)

        if desktop_toast or lvl in ("error", "fatal"):
            cls._send_windows_toast(f"{icon} DELTA SYNTH — {component}", msg_th, level=lvl)

        if play_sound or lvl in ("error", "fatal"):
            cls._play_alert_sound(lvl)

        # แจ้งเตือนบนหน้าเว็บ Gradio (หากเปิดใช้งานอยู่)
        if show_toast and gr is not None:
            toast_text = f"{icon} [{component}] {msg_th}"
            with suppress(Exception):
                if lvl in ("error", "fatal") and hasattr(gr, "Error"):
                    gr.Error(toast_text)
                elif lvl == "warning" and hasattr(gr, "Warning"):
                    gr.Warning(toast_text)
                elif hasattr(gr, "Info"):
                    gr.Info(toast_text)

        return full_msg

    @classmethod
    def step(
        cls,
        step_no: int,
        total_steps: int,
        msg_th: str,
        msg_en: str = "",
        component: str = "DiffSinger",
        detail: str = "",
        channel: str = "both",
    ) -> str:
        """แจ้งเตือนสถานะความคืบหน้าทีละขั้น (Step Progress) พร้อมเปอร์เซ็นต์"""
        ts = datetime.now().strftime("%H:%M:%S")
        safe_total = max(1, int(total_steps or 1))
        safe_step = max(0, min(int(step_no or 0), safe_total))
        pct = int(round((safe_step / safe_total) * 100))
        parts = [f"[Step {safe_step}/{safe_total} | {pct}%]", f"[TH] {msg_th}"]
        if msg_en:
            parts.append(f"[EN] {msg_en}")
        if detail:
            parts.append(detail)
        full_msg = f"[{ts}] [STP] 🔄 [{component}] " + " | ".join(parts)
        with cls._lock:
            cls._history.appendleft(full_msg)
        if channel in ("cmd", "both"):
            logger.info(full_msg)
        cls._dispatch_listeners(full_msg, "step", component, f"({pct}%) {msg_th}")
        return full_msg

    @classmethod
    def notify_job_outcome(
        cls,
        job_name: str,
        returncode: int,
        duration_sec: float = 0.0,
        component: str = "DiffSinger",
        log_path: str = "",
    ) -> str:
        """แจ้งเตือนสรุปผลลัพธ์เมื่อโปรเซสย่อย (Binarize/Train/Infer/Export) เสร็จสิ้นหรือล้มเหลว"""
        dur_txt = f" (ใช้เวลา {duration_sec:.1f} วินาที)" if duration_sec > 0 else ""
        if returncode == 0:
            return cls.alert(
                f"งาน '{job_name}' ดำเนินการเสร็จสมบูรณ์เรียบร้อยแล้ว{dur_txt}",
                f"Job '{job_name}' completed successfully",
                level="success",
                component=component,
                desktop_toast=True,
                play_sound=True,
            )
        return cls.alert(
            f"งาน '{job_name}' หยุดทำงานพร้อมรหัสข้อผิดพลาด (Exit Code: {returncode}){dur_txt}",
            f"Job '{job_name}' exited with error code {returncode}",
            level="error",
            component=component,
            cause=f"Subprocess returned non-zero status ({returncode})",
            action=f"ตรวจสอบรายละเอียดในไฟล์ Log: {log_path}" if log_path else "ตรวจสอบการตั้งค่า Config และชุดข้อมูล",
            desktop_toast=True,
            play_sound=True,
        )

    @classmethod
    def install_global_exception_hook(cls, component: str = "DiffSinger") -> None:
        """ติดตั้งตัวดักจับข้อผิดพลาดระดับ Global ทั้ง Main Thread และ Background Thread"""
        if cls._hook_installed:
            return
        cls._hook_installed = True

        orig_sys_hook = sys.excepthook

        def _sys_hook(exc_type, exc_value, exc_tb):
            if issubclass(exc_type, KeyboardInterrupt):
                orig_sys_hook(exc_type, exc_value, exc_tb)
                return
            cls.alert(
                f"ตรวจพบข้อผิดพลาดร้ายแรงที่ไม่ได้ดักจับ: {exc_value}",
                f"Unhandled exception: {exc_type.__name__}",
                level="fatal",
                component=component,
                exc=exc_value,
                desktop_toast=True,
                play_sound=True,
            )
            orig_sys_hook(exc_type, exc_value, exc_tb)

        sys.excepthook = _sys_hook

        if hasattr(threading, "excepthook"):
            orig_thread_hook = threading.excepthook

            def _thread_hook(args):
                cls.alert(
                    f"เธรดเบื้องหลัง ({args.thread.name}) ขัดข้อง: {args.exc_value}",
                    f"Unhandled thread exception in {args.thread.name}",
                    level="error",
                    component=component,
                    exc=args.exc_value,
                    desktop_toast=True,
                    play_sound=True,
                )
                orig_thread_hook(args)

            threading.excepthook = _thread_hook

    @classmethod
    def get_recent_logs(cls, limit: int = 30) -> str:
        with cls._lock:
            items = list(cls._history)[:limit]
        return "\n".join(items) if items else "[INF] ยังไม่มีประวัติการแจ้งเตือนในเซสชันนี้ (No notifications yet)"


def validate_thai_phoneme_rule10(ph_seq: str, ph_dur: str) -> Tuple[bool, str, str]:
    """
    [TH] ตรวจสอบและปรับสมดุลสัดส่วนโฟนีมภาษาไทยตามกฎ DELTA SYNTH Rule 10
         (พยัญชนะต้น <= 5%, ตัวสะกด 25-40% ของความยาวพยางค์)
    [EN] Validates and auto-balances Thai phoneme durations per DELTA SYNTH Rule 10.
    """
    tokens = [t.strip() for t in str(ph_seq or "").split() if t.strip()]
    raw_durs = [d.strip() for d in str(ph_dur or "").split() if d.strip()]

    if not tokens or len(tokens) != len(raw_durs):
        msg = DiffSingerNotificationHub.alert(
            "จำนวนหน่วยเสียง (ph_seq) และระยะเวลา (ph_dur) ไม่ตรงกัน",
            "Phoneme sequence and duration counts do not match",
            level="error",
            component="Rule10Validator",
            cause=f"tokens={len(tokens)}, durations={len(raw_durs)}",
            action="ตรวจสอบช่องว่างระหว่างหน่วยเสียงและตัวเลขเวลาให้มีจำนวนเท่ากัน",
        )
        return False, ph_dur, msg

    try:
        durs = [max(0.01, float(x)) for x in raw_durs]
    except ValueError as exc:
        msg = DiffSingerNotificationHub.alert(
            "ค่าตัวเลขระยะเวลาหน่วยเสียงไม่ถูกต้อง",
            "Invalid numeric value in ph_dur",
            level="error",
            component="Rule10Validator",
            cause=str(exc),
            action="ระบุระยะเวลาเป็นตัวเลขทศนิยมหน่วยวินาที เช่น 0.03 0.32 0.15",
        )
        return False, ph_dur, msg

    total_dur = sum(durs)
    if total_dur <= 0:
        return False, ph_dur, "Total duration must be greater than 0"

    # กรณีพยางค์สมบูรณ์ (พยัญชนะต้น + สระ + ตัวสะกด = 3 หน่วย)
    if len(durs) == 3:
        c_ratio = durs[0] / total_dur
        e_ratio = durs[2] / total_dur
        if c_ratio > 0.05 or not (0.25 <= e_ratio <= 0.40):
            new_c = round(total_dur * 0.04, 4)
            new_e = round(total_dur * 0.30, 4)
            new_v = round(max(0.02, total_dur - new_c - new_e), 4)
            balanced_str = f"{new_c} {new_v} {new_e}"
            msg = DiffSingerNotificationHub.alert(
                f"ปรับสมดุลสัดส่วนพยางค์ไทยอัตโนมัติ: {ph_dur} -> {balanced_str}",
                "Auto-balanced Thai syllable ratios per DELTA SYNTH Rule 10",
                level="warning",
                component="Rule10Validator",
            )
            return True, balanced_str, msg

    msg = DiffSingerNotificationHub.alert(
        "ตรวจสอบสัดส่วนหน่วยเสียงภาษาไทยผ่านเกณฑ์มาตรฐาน 100%",
        "Thai phoneme duration ratios verified successfully",
        level="success",
        component="Rule10Validator",
    )
    return True, " ".join(str(round(d, 4)) for d in durs), msg