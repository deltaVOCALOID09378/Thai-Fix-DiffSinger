# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: app.py
# Version: 1.4
# Target Folder: root/
# Purpose: DELTA SYNTH DiffSinger Gradio WebUI (Zero-Sprawl Per-Project Configs, Separate binary_acoustic/binary_variance, Wired Finetune & Save Controls, Bilingual Diagnostics).
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: OpenVPI DiffSinger & DELTA SYNTH
# ==============================================================================

import csv
import gc
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import wave
from collections import OrderedDict
from datetime import datetime

import yaml

try:
    import gradio as gr
except ImportError:
    gr = None

# ─── Path Setup ───────────────────────────────────────────────
ROOT_DIR = pathlib.Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / "data"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
DICTIONARIES_DIR = ROOT_DIR / "dictionaries"
CONFIGS_DIR = ROOT_DIR / "configs"
SCRIPTS_DIR = ROOT_DIR / "scripts"

os.environ["PYTHONPATH"] = str(ROOT_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.bilingual_logger import (
    ensure_utf8_stdio,
    format_bilingual,
    log_error,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()

# ─── Global State ─────────────────────────────────────────────
_active_process = None
_process_lock = threading.Lock()
_log_buffer = ""
_log_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════
#  CUSTOM CSS — DELTA SYNTH Corporate Dark Theme
# ═══════════════════════════════════════════════════════════════
CUSTOM_CSS = """
/* ── Global ── */
.gradio-container {
    max-width: 1400px !important;
    font-family: 'Leelawadee UI', 'Segoe UI', Tahoma, sans-serif !important;
    background-color: #1A1A1A !important;
    color: #F0F0F0 !important;
}

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1A1A1A, #2A2A2A);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 20px;
    border: 1px solid #CC2200;
    box-shadow: 0 8px 32px rgba(204, 34, 0, 0.2);
}
.app-header h1 {
    color: #F0F0F0 !important;
    font-size: 2.2em;
    font-weight: 800;
    margin: 0 0 6px 0;
}
.app-header p {
    color: #D4D4E0;
    font-size: 1.05em;
    margin: 0;
}

/* ── Status Badges ── */
.status-ok { color: #4ade80; font-weight: 600; }
.status-warn { color: #fbbf24; font-weight: 600; }
.status-err { color: #f87171; font-weight: 600; }

/* ── Cards ── */
.gr-box, div.gradio-container > div {
    background-color: #242424 !important;
    border: 1px solid #333333 !important;
}

/* ── Log Output ── */
.log-output textarea {
    font-family: 'Cascadia Code', 'Consolas', monospace !important;
    font-size: 0.85em !important;
    background: #0d1117 !important;
    color: #c9d1d9 !important;
    border: 1px solid #CC2200 !important;
    border-radius: 10px !important;
}

/* ── Buttons ── */
.primary-btn, .gr-button-primary {
    background: linear-gradient(90deg, #991100 0%, #CC2200 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    transition: all 0.3s ease !important;
}
.primary-btn:hover, .gr-button-primary:hover {
    background: linear-gradient(90deg, #CC2200 0%, #FF4422 100%) !important;
    box-shadow: 0 6px 20px rgba(255, 68, 34, 0.7) !important;
}
.danger-btn {
    background: linear-gradient(135deg, #550000, #880000) !important;
    border: 1px solid #CC2200 !important;
    color: #F0F0F0 !important;
}
.success-btn {
    background: linear-gradient(135deg, #008800, #00AA00) !important;
    border: none !important;
    color: #FFFFFF !important;
}

/* ── Accessibility (WCAG AA/AAA Focus, Tap Targets & Contrast) ── */
button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, a:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid #FF8844 !important;
    outline-offset: 2px !important;
}
button, .gr-button, .primary-btn, .danger-btn, .success-btn {
    min-height: 48px !important;
    min-width: 48px !important;
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
}
"""


# ═══════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def get_timestamp():
    return datetime.now().strftime("%H:%M:%S")


def log_msg(msg, level="INFO", *, th=None, en=None, code="DS-APP", fix_th=None, fix_en=None):
    """Formats UI log lines and emits structured bilingual alerts on WARN/ERROR via bilingual_logger."""
    lvl = (level or "INFO").upper()
    if lvl in ("ERROR", "WARN"):
        th_txt = th or msg
        en_txt = en or msg
        if lvl == "ERROR":
            log_error(th_txt, en_txt, code=code, fix_th=fix_th, fix_en=fix_en)
        else:
            log_warn(th_txt, en_txt, code=code, fix_th=fix_th, fix_en=fix_en)
        return f"[{get_timestamp()}]\n{format_bilingual(th_txt, en_txt, level=lvl, code=code, fix_th=fix_th, fix_en=fix_en)}"

    icons = {"INFO": "ℹ️", "OK": "✅", "WARN": "⚠️", "ERROR": "❌", "RUN": "🔄"}
    icon = icons.get(lvl, "📌")
    return f"[{get_timestamp()}] {icon} {msg}"


def safe_yaml_dump(data):
    return yaml.safe_dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False)


def _write_text_atomic(target: pathlib.Path, content: str) -> pathlib.Path:
    target = pathlib.Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def _sanitize_project_name(project_name: str) -> str:
    return re.sub(r'[\\/*?:"<>|\s]+', "_", (project_name or "").strip()).strip("._")


def _is_inside_configs_dir(path: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(CONFIGS_DIR.resolve())
        return True
    except ValueError:
        return False


def get_python_executable():
    """Get the Python executable, preferring bundled runtime or venv."""
    for candidate in (
        ROOT_DIR / "runtime" / "python.exe",
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def clear_vram_safe():
    """Zero-Leak Memory Purge."""
    try:
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_subprocess_streaming(cmd, cwd=None):
    """Run a subprocess and yield output lines in real-time."""
    global _active_process
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd or str(ROOT_DIR),
            env=env,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        with _process_lock:
            _active_process = process

        output = ""
        for line in iter(process.stdout.readline, ""):
            if line:
                output += line
                yield output

        process.wait()
        ret = process.returncode
        if ret == 0:
            output += f"\n{log_msg('[TH] กระบวนการเสร็จสมบูรณ์! / [EN] Process completed successfully!', 'OK')}\n"
        else:
            output += (
                "\n"
                + log_msg(
                    f"Process exited with code {ret}",
                    "ERROR",
                    th=f"กระบวนการล้มเหลว รหัสข้อผิดพลาด {ret}",
                    en=f"Subprocess failed with exit code {ret}",
                    code="DS-APP-PROC",
                    fix_th="ตรวจสอบข้อความ Error ด้านบนและตรวจสอบไฟล์ Config / ชุดข้อมูลให้ครบถ้วน",
                    fix_en="Inspect the error output above and verify config/dataset integrity.",
                )
                + "\n"
            )
        yield output

    except Exception as e:
        yield (
            log_msg(
                f"Error: {e}",
                "ERROR",
                th=f"ไม่สามารถรันคำสั่งย่อยได้: {e}",
                en=f"Failed to launch subprocess: {e}",
                code="DS-APP-LAUNCH",
            )
            + "\n"
        )
    finally:
        with _process_lock:
            _active_process = None
        clear_vram_safe()


def stop_active_process():
    """Stop the currently running subprocess."""
    global _active_process
    with _process_lock:
        if _active_process and _active_process.poll() is None:
            try:
                if os.name == "nt":
                    _active_process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    _active_process.terminate()
                _active_process.wait(timeout=10)
                clear_vram_safe()
                return log_msg("[TH] หยุดการทำงานสำเร็จ / [EN] Process stopped successfully.", "OK")
            except subprocess.TimeoutExpired:
                _active_process.kill()
                clear_vram_safe()
                return log_msg(
                    "Force-killed active process",
                    "WARN",
                    th="บังคับปิดโปรเซสหลังหมดเวลารอ",
                    en="Active process was force-killed after timeout.",
                    code="DS-APP-KILL",
                )
            except Exception as e:
                return log_msg(
                    f"Error stopping process: {e}",
                    "ERROR",
                    th=f"ไม่สามารถหยุดการทำงานได้: {e}",
                    en=f"Error stopping process: {e}",
                    code="DS-APP-STOP",
                )
    return log_msg(
        "No active process",
        "WARN",
        th="ไม่มีกระบวนการที่กำลังทำงานอยู่",
        en="No active process to stop.",
        code="DS-APP-IDLE",
    )


def get_audio_info(filepath):
    """Get basic audio file info (sample rate, channels, duration)."""
    try:
        ext = pathlib.Path(filepath).suffix.lower()
        if ext == ".wav":
            with wave.open(str(filepath), "r") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                frames = wf.getnframes()
                dur = frames / sr
                return {"sample_rate": sr, "channels": ch, "duration": dur, "frames": frames}
        else:
            try:
                import librosa
                y, sr = librosa.load(str(filepath), sr=None, mono=False)
                ch = 1 if y.ndim == 1 else y.shape[0]
                dur = (len(y) if y.ndim == 1 else y.shape[1]) / sr
                return {"sample_rate": sr, "channels": ch, "duration": dur}
            except ImportError:
                return None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
#  TAB 1: SYSTEM INFO & SETUP
# ═══════════════════════════════════════════════════════════════
def detect_system_info():
    """Auto-detect all system information."""
    info_lines = []
    info_lines.append("═" * 60)
    info_lines.append("   🖥️  SYSTEM INFORMATION  (ข้อมูลระบบส่วนกลาง)")
    info_lines.append("═" * 60)
    info_lines.append(f"\n📌 OS: {platform.system()} {platform.release()} ({platform.machine()})")

    cpu_name = platform.processor() or "Unknown"
    try:
        import psutil
        cpu_count = psutil.cpu_count(logical=True)
        cpu_phys = psutil.cpu_count(logical=False)
        ram = psutil.virtual_memory()
        ram_gb = ram.total / (1024 ** 3)
        info_lines.append(f"📌 CPU: {cpu_name}")
        info_lines.append(f"   Cores: {cpu_phys} physical / {cpu_count} logical")
        info_lines.append(f"📌 RAM: {ram_gb:.1f} GB total / {ram.available / (1024 ** 3):.1f} GB available")
    except ImportError:
        info_lines.append(f"📌 CPU: {cpu_name}")

    info_lines.append(f"\n📌 Python: {sys.version.split()[0]}")
    info_lines.append(f"   Executable: {get_python_executable()}")

    try:
        import torch
        info_lines.append(f"📌 PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            info_lines.append(f"✅ CUDA: {torch.version.cuda}")
            info_lines.append(f"✅ GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
        else:
            info_lines.append("⚠️ CUDA: Not available — ระบบจะสลับไปใช้ CPU (CPU Mode)")
    except ImportError:
        info_lines.append("❌ PyTorch: Not installed!")

    info_lines.append("\n" + "═" * 60)
    info_lines.append("   ⚙️  AUTO-CONFIGURED SETTINGS  (การตั้งค่าที่แนะนำอัตโนมัติ)")
    info_lines.append("═" * 60)
    settings = auto_detect_training_settings()
    for key, val in settings.items():
        info_lines.append(f"   {key}: {val}")

    return "\n".join(info_lines)


def auto_detect_training_settings():
    settings = OrderedDict()
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    if has_cuda:
        try:
            import torch
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            gpu_mem = 4.0
        settings["Accelerator (ตัวเร่ง)"] = "auto (CUDA GPU)"
        settings["Precision (ความแม่นยำ)"] = "16-mixed"
        settings["Strategy Backend"] = "nccl"
        if gpu_mem >= 12:
            settings["Max Batch Frames"] = "50000"
            settings["Max Batch Size"] = "64"
        elif gpu_mem >= 8:
            settings["Max Batch Frames"] = "40000"
            settings["Max Batch Size"] = "48"
        else:
            settings["Max Batch Frames"] = "20000"
            settings["Max Batch Size"] = "16"
    else:
        settings["Accelerator"] = "cpu"
        settings["Precision"] = "32-true (CPU ไม่รองรับ mixed precision)"
        settings["Strategy Backend"] = "gloo"
        settings["Max Batch Frames"] = "16000"
        settings["Max Batch Size"] = "8"

    try:
        import psutil
        settings["Num Workers"] = str(min(psutil.cpu_count(logical=False) or 2, 4))
    except ImportError:
        settings["Num Workers"] = "2"

    return settings


# ═══════════════════════════════════════════════════════════════
#  TAB 2: DATA MANAGER
# ═══════════════════════════════════════════════════════════════
def list_existing_projects():
    projects = []
    if DATA_DIR.exists():
        for d in sorted(DATA_DIR.iterdir()):
            if d.is_dir() and (d / "raw").exists():
                projects.append(d.name)
    return projects


def _gr_update(**kwargs):
    return gr.update(**kwargs) if gr is not None else kwargs


def create_project(project_name, speaker_name, speaker_id, language):
    safe_name = _sanitize_project_name(project_name)
    if not safe_name:
        return (
            log_msg(
                "Missing project name",
                "ERROR",
                th="กรุณาระบุชื่อโปรเจกต์ให้ถูกต้อง",
                en="Please provide a valid project name.",
                code="DS-APP-PROJ",
            ),
            _gr_update(),
        )

    speaker_name = speaker_name.strip() if speaker_name else safe_name
    speaker_id = int(speaker_id) if speaker_id else 0

    project_dir = DATA_DIR / safe_name
    raw_dir = project_dir / "raw"
    wavs_dir = raw_dir / "wavs"
    binary_aco_dir = project_dir / "binary_acoustic"
    binary_var_dir = project_dir / "binary_variance"
    export_dir = project_dir / "export"

    if project_dir.exists():
        return (
            log_msg(
                f"Project '{safe_name}' exists",
                "WARN",
                th=f"โปรเจกต์ '{safe_name}' มีอยู่แล้วในระบบ!",
                en=f"Project '{safe_name}' already exists.",
                code="DS-APP-EXISTS",
            ),
            _gr_update(),
        )

    try:
        wavs_dir.mkdir(parents=True, exist_ok=True)
        binary_aco_dir.mkdir(parents=True, exist_ok=True)
        binary_var_dir.mkdir(parents=True, exist_ok=True)
        export_dir.mkdir(parents=True, exist_ok=True)

        with open(raw_dir / "transcriptions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "ph_seq", "ph_dur"])

        meta = {
            "project_name": safe_name,
            "speaker_name": speaker_name,
            "speaker_id": speaker_id,
            "language": language if language else "th",
            "created_at": datetime.now().isoformat(),
            "sample_rate": 44100,
        }
        with open(project_dir / "project_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        msg = log_msg(f"[TH] สร้างโปรเจกต์ '{safe_name}' สำเร็จ! / [EN] Project '{safe_name}' created.", "OK")
        return msg, _gr_update(choices=list_existing_projects(), value=safe_name)

    except Exception as e:
        return (
            log_msg(
                f"Creation failed: {e}",
                "ERROR",
                th=f"ไม่สามารถสร้างโปรเจกต์ได้: {e}",
                en=f"Failed to create project: {e}",
                code="DS-APP-CREATE",
            ),
            _gr_update(),
        )


def upload_audio_files(project_name, files):
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ"), ""

    wavs_dir = DATA_DIR / project_name / "raw" / "wavs"
    if not wavs_dir.exists():
        return log_msg("Missing folder", "ERROR", th=f"ไม่พบโฟลเดอร์โปรเจกต์: {wavs_dir}", en=f"Project folder not found: {wavs_dir}", code="DS-APP-404"), ""

    if not files:
        return log_msg("No files", "WARN", th="ไม่มีไฟล์ที่เลือก", en="No files selected.", code="DS-APP-EMPTY"), ""

    log = [log_msg(f"[TH] เริ่มอัปโหลด {len(files)} ไฟล์ / [EN] Uploading {len(files)} files...", "RUN")]
    success_count, skip_count, error_count = 0, 0, 0

    for file_path in files:
        fname = pathlib.Path(file_path).name
        ext = pathlib.Path(fname).suffix.lower()

        if ext not in (".wav", ".flac"):
            log.append(log_msg(f"Skipped '{fname}'", "WARN", th=f"ข้าม '{fname}' — ไม่รองรับนามสกุล '{ext}'", en=f"Skipped unsupported file '{fname}' ({ext})", code="DS-APP-EXT"))
            skip_count += 1
            continue

        dest = wavs_dir / fname
        if dest.exists():
            skip_count += 1
            continue

        try:
            shutil.copy2(file_path, dest)
            success_count += 1
        except Exception as e:
            error_count += 1
            log.append(log_msg(f"Error '{fname}': {e}", "ERROR", th=f"คัดลอก '{fname}' ไม่สำเร็จ: {e}", en=f"Failed copying '{fname}': {e}", code="DS-APP-COPY"))

    log.append(
        log_msg(
            f"[TH] สรุป: สำเร็จ {success_count}, ข้าม {skip_count}, ผิดพลาด {error_count} / [EN] Summary: Success {success_count}, Skipped {skip_count}, Errors {error_count}",
            "OK" if error_count == 0 else "WARN",
        )
    )
    return "\n".join(log), get_project_stats(project_name)


def get_project_stats(project_name):
    if not project_name:
        return "[TH] ยังไม่ได้เลือกโปรเจกต์ / [EN] No project selected"
    wavs_dir = DATA_DIR / project_name / "raw" / "wavs"
    if not wavs_dir.exists():
        return "[TH] ไม่พบโฟลเดอร์โปรเจกต์ / [EN] Project not found"
    audio_files = list(wavs_dir.glob("*.wav")) + list(wavs_dir.glob("*.flac"))
    return f"[TH] จำนวนไฟล์เสียงในระบบ: {len(audio_files)} ไฟล์ / [EN] Audio files loaded: {len(audio_files)}"


def remove_duplicates(project_name):
    """Removes byte-identical duplicate audio files inside data/<project>/raw/wavs."""
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")
    wavs_dir = DATA_DIR / project_name / "raw" / "wavs"
    if not wavs_dir.is_dir():
        return log_msg("Missing wavs", "ERROR", th=f"ไม่พบโฟลเดอร์ {wavs_dir}", en=f"Audio directory not found: {wavs_dir}", code="DS-APP-404")

    seen_hashes = {}
    removed = 0
    for fp in sorted(list(wavs_dir.glob("*.wav")) + list(wavs_dir.glob("*.flac"))):
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        if digest in seen_hashes:
            fp.unlink()
            removed += 1
        else:
            seen_hashes[digest] = fp.name
    return log_msg(
        f"[TH] ตรวจสอบไฟล์ซ้ำเสร็จสิ้น: ลบไฟล์ซ้ำ {removed} ไฟล์ / [EN] Duplicate scan complete: removed {removed} duplicate file(s).",
        "OK",
    )


def scan_phonemes_from_data(project_name):
    """Scans unique phonemes from data/<project>/raw/transcriptions.csv."""
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ"), ""
    trns = DATA_DIR / project_name / "raw" / "transcriptions.csv"
    if not trns.is_file():
        return log_msg("Missing CSV", "ERROR", th=f"ไม่พบ {trns}", en=f"Not found: {trns}", code="DS-APP-CSV"), ""

    phonemes = set()
    with open(trns, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for ph in (row.get("ph_seq") or "").split():
                phonemes.add(ph.strip())
    ordered = sorted(phonemes)
    dict_text = "\n".join(f"{ph}\t{ph}" for ph in ordered if ph)
    return log_msg(f"[TH] สแกนพบหน่วยเสียง {len(ordered)} รายการ / [EN] Scanned {len(ordered)} unique phoneme(s).", "OK"), dict_text


def save_custom_dictionary(project_name, dict_content):
    """Saves per-project custom dictionary ONLY inside data/<project>/custom_dictionary.txt."""
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")
    target = DATA_DIR / project_name / "custom_dictionary.txt"
    _write_text_atomic(target, dict_content or "")
    return log_msg(f"[TH] บันทึกพจนานุกรมที่ {target} สำเร็จ / [EN] Saved custom dictionary to {target}", "OK")


def load_transcriptions(project_name):
    if not project_name:
        return ""
    trns = DATA_DIR / project_name / "raw" / "transcriptions.csv"
    if not trns.is_file():
        return "name,ph_seq,ph_dur\n"
    return trns.read_text(encoding="utf-8-sig")


def save_transcriptions(project_name, csv_text):
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")
    trns = DATA_DIR / project_name / "raw" / "transcriptions.csv"
    _write_text_atomic(trns, csv_text or "name,ph_seq,ph_dur\n")
    return log_msg(f"[TH] บันทึก {trns.name} สำเร็จ / [EN] Saved {trns}", "OK")


# ═══════════════════════════════════════════════════════════════
#  TAB 3: CONFIG GENERATOR (3-Tier Zero-Sprawl)
# ═══════════════════════════════════════════════════════════════
def _normalize_mode(model_type) -> str:
    return "variance" if str(model_type).lower().startswith("var") else "acoustic"


def _get_config_path(project_name, model_type, *, data_root: pathlib.Path | None = None):
    mode = _normalize_mode(model_type)
    safe_proj = _sanitize_project_name(project_name)
    base_data = pathlib.Path(data_root) if data_root is not None else DATA_DIR
    return base_data / safe_proj / f"config_{mode}.yaml", mode


def _get_binary_dir(project_name, model_type) -> str:
    """Returns separate binary_acoustic vs binary_variance path to prevent destructive collisions."""
    mode = _normalize_mode(model_type)
    safe_proj = _sanitize_project_name(project_name)
    return f"data/{safe_proj}/binary_{mode}"


def generate_config(
    project_name,
    model_type,
    max_updates,
    finetune_enabled,
    finetune_ckpt_path,
    *,
    data_root: pathlib.Path | None = None,
):
    safe_proj = _sanitize_project_name(project_name)
    if not safe_proj:
        return (
            log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ"),
            "",
        )

    base_data = pathlib.Path(data_root) if data_root is not None else DATA_DIR
    proj_dir = base_data / safe_proj
    if not proj_dir.exists():
        return (
            log_msg(
                f"Project folder not found: {proj_dir}",
                "ERROR",
                th=f"ไม่พบโฟลเดอร์โปรเจกต์: {proj_dir}",
                en=f"Project folder not found: {proj_dir}",
                code="DS-APP-404",
            ),
            "",
        )

    cfg_path, mode = _get_config_path(safe_proj, model_type, data_root=base_data)
    if _is_inside_configs_dir(cfg_path):
        return (
            log_msg(
                "Refusing to write inside configs/",
                "ERROR",
                th="ไม่อนุญาตให้แก้ไขไฟล์ในโฟลเดอร์ configs/ โดยตรง",
                en="Refusing to mutate immutable configs/ directory.",
                code="DS-APP-SPRAWL",
            ),
            "",
        )

    meta_path = proj_dir / "project_meta.json"
    meta = {}
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f) or {}
        except Exception:
            meta = {}

    speaker_name = meta.get("speaker_name") or safe_proj
    speaker_id = int(meta.get("speaker_id", 0) or 0)
    language = meta.get("language") or "th"

    custom_dict = proj_dir / "custom_dictionary.txt"
    dict_rel = f"data/{safe_proj}/custom_dictionary.txt" if custom_dict.exists() else "dictionaries/thai_dict.txt"

    test_prefixes = []
    trns_path = proj_dir / "raw" / "transcriptions.csv"
    if trns_path.exists():
        try:
            with open(trns_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if row and row[0].strip():
                        test_prefixes.append(row[0].strip())
                        if len(test_prefixes) >= 3:
                            break
        except Exception:
            pass

    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    clean_ft_ckpt = (finetune_ckpt_path or "").strip() or None
    cfg = {
        "base_config": [f"configs/{mode}.yaml"],
        "dictionaries": {language: dict_rel},
        "extra_phonemes": ["AP", "SP"],
        "merged_phoneme_groups": [],
        "datasets": [{
            "raw_data_dir": f"data/{safe_proj}/raw",
            "speaker": speaker_name,
            "spk_id": speaker_id,
            "language": language,
            "test_prefixes": test_prefixes or ["test"],
        }],
        "binary_data_dir": _get_binary_dir(safe_proj, mode),
        "binarization_args": {"num_workers": 2, "shuffle": True},
        "pe": "rmvpe",
        "pe_ckpt": "checkpoints/rmvpe/model.pt",
        "hnsep": "vr",
        "hnsep_ckpt": "checkpoints/vr/model.pt",
        "diffusion_type": "reflow",
        "max_batch_frames": 32000 if has_cuda else 16000,
        "max_batch_size": 24 if has_cuda else 8,
        "max_updates": int(max_updates) if max_updates else 160000,
        "val_check_interval": 2000,
        "num_ckpt_keep": 5,
        "pl_trainer_devices": "auto",
        "pl_trainer_accelerator": "auto" if has_cuda else "cpu",
        "pl_trainer_precision": "16-mixed" if has_cuda else "32-true",
        "finetune_enabled": bool(finetune_enabled),
        "finetune_ckpt_path": clean_ft_ckpt if finetune_enabled else None,
    }
    if mode == "variance":
        cfg.update({
            "predict_dur": True,
            "predict_pitch": True,
            "predict_energy": False,
            "predict_breathiness": False,
        })

    yaml_text = safe_yaml_dump(cfg)
    _write_text_atomic(cfg_path, yaml_text)
    log_ok(
        f"สร้างและบันทึก Config ประจำโปรเจกต์ที่ {cfg_path} สำเร็จ (binary={cfg['binary_data_dir']})",
        f"Generated thin per-project config at {cfg_path} (binary={cfg['binary_data_dir']})",
        code="DS-APP-CFG",
    )
    return log_msg(f"[TH] สร้างและบันทึก Config ที่ {cfg_path} สำเร็จ / [EN] Saved {cfg_path}", "OK"), yaml_text


def save_config(project_name, model_type, yaml_text, *, data_root: pathlib.Path | None = None):
    safe_proj = _sanitize_project_name(project_name)
    if not safe_proj:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")

    cfg_path, _ = _get_config_path(safe_proj, model_type, data_root=data_root)
    if _is_inside_configs_dir(cfg_path):
        return log_msg(
            "Refusing to mutate configs/",
            "ERROR",
            th="ไม่อนุญาตให้บันทึกทับไฟล์ใน configs/",
            en="Refusing to write inside immutable configs/ directory.",
            code="DS-APP-SPRAWL",
        )
    try:
        parsed = yaml.safe_load(yaml_text)
        if not isinstance(parsed, dict):
            raise ValueError("YAML root must be a key-value mapping")
        _write_text_atomic(cfg_path, yaml_text)
        log_ok(f"บันทึก Config ที่ {cfg_path} สำเร็จ", f"Saved config to {cfg_path}", code="DS-APP-SAVE")
        return log_msg(f"[TH] บันทึก Config ที่ {cfg_path} สำเร็จ / [EN] Saved {cfg_path}", "OK")
    except Exception as e:
        return log_msg(
            f"Invalid YAML: {e}",
            "ERROR",
            th=f"โครงสร้าง YAML ไม่ถูกต้อง: {e}",
            en=f"Invalid YAML syntax: {e}",
            code="DS-APP-YAML",
            fix_th="ตรวจสอบการเยื้องบรรทัดและเครื่องหมาย : ใน YAML ก่อนกดบันทึกอีกครั้ง",
            fix_en="Fix YAML indentation and key: value syntax before saving again.",
        )


# ═══════════════════════════════════════════════════════════════
#  TAB 4: PREPROCESSING
# ═══════════════════════════════════════════════════════════════
def run_binarize(project_name, model_type):
    if not project_name:
        yield log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")
        return
    cfg_path, mode = _get_config_path(project_name, model_type)
    if not cfg_path.exists():
        yield log_msg(
            f"Config not found: {cfg_path}",
            "ERROR",
            th=f"ไม่พบไฟล์ {cfg_path.name} กรุณากด 'สร้างการตั้งค่าอัตโนมัติ' ในแท็บ Config ก่อน",
            en=f"Config not found: {cfg_path}. Generate it in the Config tab first.",
            code="DS-APP-CFG-404",
        )
        return
    cmd = [get_python_executable(), str(SCRIPTS_DIR / "binarize.py"), "--config", str(cfg_path), "--reset"]
    yield from run_subprocess_streaming(cmd)


# ═══════════════════════════════════════════════════════════════
#  TAB 5: TRAINING
# ═══════════════════════════════════════════════════════════════
def run_training(project_name, model_type, exp_name, resume):
    if not project_name:
        yield log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อน", en="Please select a project first.", code="DS-APP-NO-PROJ")
        return
    cfg_path, mode = _get_config_path(project_name, model_type)
    if not cfg_path.exists():
        yield log_msg(
            f"Config not found: {cfg_path}",
            "ERROR",
            th=f"ไม่พบไฟล์ {cfg_path.name} กรุณาสร้าง Config ก่อนเริ่มเทรน",
            en=f"Config not found: {cfg_path}. Generate it before training.",
            code="DS-APP-CFG-404",
        )
        return
    exp_name = (exp_name or "").strip() or f"{project_name}_{mode}"
    cmd = [get_python_executable(), str(SCRIPTS_DIR / "train.py"), "--config", str(cfg_path), "--exp_name", exp_name]
    if not resume:
        cmd.append("--reset")
    try:
        import torch
        if not torch.cuda.is_available():
            cmd.extend(["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"])
    except Exception:
        cmd.extend(["--hparams", "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true"])
    yield from run_subprocess_streaming(cmd)


def list_checkpoints(exp_name):
    if not exp_name:
        return "[TH] ยังไม่ได้เลือก Experiment / [EN] No experiment selected"
    exp_dir = CHECKPOINTS_DIR / exp_name
    if not exp_dir.exists():
        return "[TH] ไม่พบโฟลเดอร์ Experiment / [EN] Experiment folder not found"
    ckpts = sorted(exp_dir.glob("*.ckpt"))
    if not ckpts:
        return "[TH] ไม่มี Checkpoint / [EN] No checkpoints found"
    return "\n".join(c.name for c in ckpts)


def list_all_experiments():
    exps = []
    if CHECKPOINTS_DIR.exists():
        for cfg in sorted(CHECKPOINTS_DIR.rglob("config.yaml")):
            rel = cfg.parent.relative_to(CHECKPOINTS_DIR).as_posix()
            if rel != "." and rel not in exps:
                exps.append(rel)
    return exps or ["my_model"]


# ═══════════════════════════════════════════════════════════════
#  TAB 6: EXPORT
# ═══════════════════════════════════════════════════════════════
def run_export(project_name, exp_name, export_type, ckpt_step):
    if not exp_name:
        yield log_msg("No experiment", "ERROR", th="กรุณาเลือก Experiment ก่อน", en="Please select an experiment first.", code="DS-APP-EXP")
        return
    out_dir = (DATA_DIR / project_name / "export") if project_name else (ROOT_DIR / "artifacts" / exp_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "Variance" in str(export_type):
        subcmd = "variance"
    elif "Vocoder" in str(export_type):
        subcmd = "nsf-hifigan"
    else:
        subcmd = "acoustic"
    cmd = [get_python_executable(), str(SCRIPTS_DIR / "export.py"), subcmd, "--exp", exp_name, "--out", str(out_dir)]
    if ckpt_step and str(ckpt_step).strip().isdigit():
        cmd.extend(["--ckpt", str(ckpt_step).strip()])
    yield from run_subprocess_streaming(cmd)


def package_for_openutau(project_name, exp_name, voicebank_name, author, description, version, web_link):
    """Creates character.txt/character.yaml alongside exported ONNX artifacts in data/<project>/export."""
    if not project_name:
        return log_msg("No project", "ERROR", th="กรุณาเลือกโปรเจกต์ก่อนแพ็ค OpenUtau", en="Select a project before packaging for OpenUtau.", code="DS-APP-PKG")
    export_dir = DATA_DIR / project_name / "export"
    if not export_dir.is_dir() or not list(export_dir.glob("*.onnx")):
        return log_msg(
            "No exported ONNX files found",
            "WARN",
            th=f"ไม่พบไฟล์ .onnx ใน {export_dir} กรุณากด 'ส่งออกเป็น ONNX' ก่อนแพ็ค",
            en=f"No .onnx files found in {export_dir}. Run ONNX Export before packaging.",
            code="DS-APP-PKG-404",
        )
    vb_name = (voicebank_name or "").strip() or project_name
    _write_text_atomic(
        export_dir / "character.txt",
        f"name={vb_name}\nauthor={author or 'DELTA SYNTH'}\nversion={version or '1.0.0'}\n"
        f"web={web_link or ''}\ndescription={description or ''}\n",
    )
    return log_msg(f"[TH] สร้างไฟล์ metadata OpenUtau ที่ {export_dir} สำเร็จ / [EN] OpenUtau metadata written to {export_dir}", "OK")


# ═══════════════════════════════════════════════════════════════
#  BUILD GRADIO UI (DELTA SYNTH STANDARD)
# ═══════════════════════════════════════════════════════════════
def build_ui():
    if gr is None:
        raise RuntimeError("Gradio is not installed. Install it via: pip install 'gradio>=4.44.0'")

    with gr.Blocks(css=CUSTOM_CSS, title="DiffSinger Trainer UI (DELTA SYNTH)", analytics_enabled=False) as app:
        gr.HTML("""
        <header class="app-header" role="banner" aria-label="DELTA SYNTH DiffSinger Studio Header">
            <h1>🎵 DiffSinger AI Trainer (DELTA SYNTH Unified)</h1>
            <p>ระบบเทรนคลังเสียง DiffSinger AI อัจฉริยะ — รองรับการทำงานผ่าน CPU (Intel/AMD) & NVIDIA GPU</p>
        </header>
        """)

        with gr.Tabs():
            with gr.Tab("🖥️ ข้อมูลระบบ (System Info)"):
                sys_refresh_btn = gr.Button("🔄 ตรวจจับสเปคระบบ (Detect System Hardware)", elem_classes=["primary-btn"])
                sys_info_box = gr.Textbox(label="รายละเอียดฮาร์ดแวร์ (Hardware Details)", lines=20, interactive=False, elem_classes=["log-output"])
                sys_refresh_btn.click(fn=detect_system_info, outputs=sys_info_box)

            with gr.Tab("📂 จัดการชุดข้อมูล (Data Manager)"):
                with gr.Accordion("🆕 สร้างโปรเจกต์ใหม่ (New Project)", open=True):
                    with gr.Row():
                        new_proj_name = gr.Textbox(label="ชื่อโปรเจกต์ (Project Name)", placeholder="my_voicebank", scale=2)
                        new_speaker_name = gr.Textbox(label="ชื่อผู้พูด (Speaker Name)", placeholder="Singer01", scale=2)
                        new_speaker_id = gr.Number(label="หมายเลขผู้พูด (Speaker ID)", value=0, precision=0, scale=1)
                    with gr.Row():
                        new_language = gr.Dropdown(label="ภาษา (Language)", choices=["th", "en", "ja", "zh", "Custom-Language"], value="th", scale=3)
                        create_proj_btn = gr.Button("✨ สร้างโปรเจกต์ (Create Project)", elem_classes=["success-btn"], scale=1)
                data_log = gr.Textbox(label="📋 บันทึกการทำงาน (Log)", lines=3, interactive=False, elem_classes=["log-output"])

                with gr.Row():
                    project_selector = gr.Dropdown(label="เลือกโปรเจกต์ (Select Project)", choices=list_existing_projects(), scale=3)

                with gr.Accordion("🎵 อัปโหลดไฟล์เสียง (Upload Audio)", open=False):
                    audio_upload = gr.File(label="เลือกไฟล์เสียง (Select Audio .wav, .flac)", file_count="multiple")
                    upload_btn = gr.Button("📤 อัปโหลด (Upload)", elem_classes=["primary-btn"])
                    upload_log = gr.Textbox(label="📋 บันทึกการอัปโหลด (Upload Log)", lines=5, interactive=False, elem_classes=["log-output"])

                create_proj_btn.click(fn=create_project, inputs=[new_proj_name, new_speaker_name, new_speaker_id, new_language], outputs=[data_log, project_selector])
                upload_btn.click(fn=upload_audio_files, inputs=[project_selector, audio_upload], outputs=[upload_log, data_log])

            with gr.Tab("⚙️ ตั้งค่า (Config Generator)"):
                with gr.Row():
                    cfg_project = gr.Dropdown(label="โปรเจกต์ (Project)", choices=list_existing_projects())
                    cfg_model_type = gr.Radio(label="ประเภทโมเดล (Model Type)", choices=["Acoustic", "Variance"], value="Acoustic")
                with gr.Row():
                    cfg_max_updates = gr.Number(label="จำนวนรอบเทรน (Max Updates)", value=160000, precision=0)
                    cfg_finetune_enabled = gr.Checkbox(label="เปิดใช้ Fine-tune (Enable Fine-tuning)", value=False)
                    cfg_finetune_ckpt = gr.Textbox(
                        label="พาธ Pretrain Checkpoint (Finetune Checkpoint Path)",
                        placeholder="checkpoints/pretrain/acoustic_pretrain_spk-dropped.ckpt",
                    )
                with gr.Row():
                    gen_config_btn = gr.Button("🔄 สร้างการตั้งค่าอัตโนมัติ (Generate Config)", elem_classes=["primary-btn"])
                    save_config_btn = gr.Button("💾 บันทึกการแก้ไข YAML (Save Config)", elem_classes=["success-btn"])
                cfg_log = gr.Textbox(label="📋 บันทึก (Log)", interactive=False, elem_classes=["log-output"])
                cfg_yaml_preview = gr.Code(label="โครงสร้าง YAML (Config YAML — data/<project>/config_<mode>.yaml)", language="yaml", interactive=True)
                gen_config_btn.click(
                    fn=generate_config,
                    inputs=[cfg_project, cfg_model_type, cfg_max_updates, cfg_finetune_enabled, cfg_finetune_ckpt],
                    outputs=[cfg_log, cfg_yaml_preview],
                )
                save_config_btn.click(
                    fn=save_config,
                    inputs=[cfg_project, cfg_model_type, cfg_yaml_preview],
                    outputs=[cfg_log],
                )

            with gr.Tab("🔄 สกัดข้อมูล (Preprocessing)"):
                with gr.Row():
                    bin_project = gr.Dropdown(label="โปรเจกต์ (Project)", choices=list_existing_projects())
                    bin_model_type = gr.Radio(label="ประเภท (Type)", choices=["Acoustic", "Variance"], value="Acoustic")
                bin_start_btn = gr.Button("▶️ เริ่มสกัดข้อมูล (Start Binarization)", elem_classes=["primary-btn"])
                bin_stop_btn = gr.Button("⏹️ ยกเลิก (Stop)", elem_classes=["danger-btn"])
                bin_log = gr.Textbox(label="📋 ติดตามสถานะ (Live Log)", lines=20, interactive=False, elem_classes=["log-output"])
                bin_start_btn.click(fn=run_binarize, inputs=[bin_project, bin_model_type], outputs=bin_log)
                bin_stop_btn.click(fn=stop_active_process, outputs=bin_log)

            with gr.Tab("🚀 ฝึกสอนโมเดล (Training)"):
                with gr.Row():
                    train_project = gr.Dropdown(label="โปรเจกต์ (Project)", choices=list_existing_projects())
                    train_model_type = gr.Radio(label="ประเภท (Type)", choices=["Acoustic", "Variance"], value="Acoustic")
                    train_exp_name = gr.Textbox(label="รหัสทดลอง (Experiment Name)", placeholder="Auto-generated if empty")
                with gr.Row():
                    train_start_btn = gr.Button("▶️ เริ่มเทรน (Start Training)", elem_classes=["primary-btn"])
                    train_resume_btn = gr.Button("⏩ สานต่อการเทรน (Resume)", elem_classes=["success-btn"])
                    train_stop_btn = gr.Button("⏹️ หยุด (Stop)", elem_classes=["danger-btn"])
                train_log = gr.Textbox(label="📋 สถานะการฝึกสอน (Live Log)", lines=20, interactive=False, elem_classes=["log-output"])
                train_start_btn.click(fn=lambda proj, mt, exp: run_training(proj, mt, exp, resume=False), inputs=[train_project, train_model_type, train_exp_name], outputs=train_log)
                train_resume_btn.click(fn=lambda proj, mt, exp: run_training(proj, mt, exp, resume=True), inputs=[train_project, train_model_type, train_exp_name], outputs=train_log)
                train_stop_btn.click(fn=stop_active_process, outputs=train_log)

            with gr.Tab("📦 ส่งออก (Export & Package)"):
                with gr.Row():
                    exp_project = gr.Dropdown(label="โปรเจกต์ (Project)", choices=list_existing_projects())
                    exp_exp_name = gr.Dropdown(label="รหัสทดลอง (Experiment)", choices=list_all_experiments())
                    exp_type = gr.Radio(label="ประเภท (Type)", choices=["Acoustic", "Variance", "Vocoder (NSF-HiFiGAN)"], value="Acoustic")
                    exp_ckpt_step = gr.Textbox(label="Checkpoint Step (เว้นว่างเพื่อใช้ล่าสุด)", placeholder="latest")
                export_btn = gr.Button("📤 ส่งออกเป็น ONNX (Export to ONNX)", elem_classes=["primary-btn"])
                export_log = gr.Textbox(label="📋 สถานะส่งออก (Export Log)", lines=15, interactive=False, elem_classes=["log-output"])
                export_btn.click(fn=run_export, inputs=[exp_project, exp_exp_name, exp_type, exp_ckpt_step], outputs=export_log)

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860, quiet=True)