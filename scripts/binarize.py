# -*- coding: utf-8 -*-
# ==============================================================================
# Date: 11/12/2026 (พ.ศ. 2569)
# File Name: binarize.py
# Version: 1.7
# Location: scripts/binarize.py
# Credit: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#         [ Original by DiffSinger Project ]
# Description: Cross-platform (Windows + Colab) Binarizer launcher with:
#              - Safe --reset clearing (fixes WinError 5 from Explorer/Drive locks)
#              - Python 3.12/3.13 shutil.rmtree(onexc=...) compatibility
#              - Windows UTF-8 console guard & root-path deletion safeguard
#              - Bilingual logging & clean VRAM/RAM cleanup
# ==============================================================================
import gc
import importlib
import os
import shutil
import stat
import sys
import time
import traceback
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
os.environ['PYTHONPATH'] = str(root_dir)
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

IGNORED_LOCKED_FILES = {"desktop.ini", "thumbs.db", ".ds_store"}
CRITICAL_BINARY_EXTS = {".data", ".meta", ".idx", ".npz", ".npy"}


def _configure_console_utf8() -> None:
    """ป้องกัน UnicodeEncodeError เมื่อพิมพ์ภาษาไทยบนคอนโซล Windows"""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def log_bilingual(th: str, en: str) -> None:
    """แสดงผลข้อความ 2 ภาษาตามมาตรฐานของ DELTA SYNTH"""
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def _make_writable(path: Path) -> None:
    """เพิ่มสิทธิ์เขียนโดยคงสิทธิ์เดิม (รวม execute bit ของโฟลเดอร์)"""
    try:
        mode = path.stat().st_mode
        extra = stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if path.is_dir() else 0)
        os.chmod(path, mode | extra)
    except Exception:
        pass


def _force_remove_readonly(func, path, _exc) -> None:
    """ปลดสถานะ Read-Only ก่อนลบซ้ำ (รองรับทั้ง onexc ใน Python 3.12+ และ onerror)"""
    try:
        _make_writable(Path(path))
        func(path)
    except Exception:
        pass


def _rmtree_safe(target: Path) -> None:
    """ลบโฟลเดอร์ย่อยโดยรองรับ Python 3.12/3.13 (onexc) และรุ่นเก่า (onerror)"""
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_force_remove_readonly)
    else:
        shutil.rmtree(target, onerror=_force_remove_readonly)


def _resolve_safe_binary_dir(binary_dir: str) -> Path:
    """แปลงพาธ binary_data_dir ให้ปลอดภัยและป้องกันการเผลอล้างโฟลเดอร์ราก"""
    raw = Path(binary_dir)
    bin_path = raw.resolve() if raw.is_absolute() else (root_dir / raw).resolve()
    if bin_path == root_dir or bin_path == bin_path.parent:
        raise ValueError(
            f"ปฏิเสธการล้างโฟลเดอร์อันตราย / Refusing to clear unsafe path: {bin_path}"
        )
    return bin_path


def safe_clear_binary_dir(bin_path: Path, retries: int = 3) -> None:
    """
    ล้างไฟล์ภายในโฟลเดอร์ binary โดยไม่ลบตัวโฟลเดอร์แม่ทิ้ง
    ช่วยแก้ปัญหา [WinError 5] Access is denied บน Windows เมื่อ Google Drive,
    Windows Explorer หรือ Antivirus กำลังจับ handle ของโฟลเดอร์อยู่
    """
    if not bin_path.exists():
        bin_path.mkdir(parents=True, exist_ok=True)
        return

    _make_writable(bin_path)

    locked_items = []
    for child in list(bin_path.iterdir()):
        if child.name.lower() in IGNORED_LOCKED_FILES:
            continue

        removed = False
        last_err = None
        for attempt in range(retries):
            try:
                if child.is_dir() and not child.is_symlink():
                    _rmtree_safe(child)
                else:
                    _make_writable(child)
                    child.unlink(missing_ok=True)
                removed = True
                break
            except (PermissionError, OSError) as err:
                last_err = err
                time.sleep(0.35 * (attempt + 1))

        if not removed:
            locked_items.append((child, last_err))

    if locked_items:
        critical_locked = [
            p for p, _ in locked_items if p.suffix.lower() in CRITICAL_BINARY_EXTS
        ]
        for item_path, err in locked_items:
            log_bilingual(
                f"คำเตือน: ไม่สามารถลบ '{item_path.name}' ได้ (อาจถูก Google Drive / Explorer ล็อกอยู่): {err}",
                f"Warning: Could not delete '{item_path.name}' (possibly locked by Google Drive / Explorer): {err}",
            )
        if critical_locked:
            raise PermissionError(
                "ไฟล์ข้อมูลเก่าถูกโปรแกรมอื่นล็อกอยู่ กรุณาหยุดพัก Google Drive Sync ชั่วคราวหรือปิดหน้าต่างที่เปิดโฟลเดอร์นี้ไว้: "
                + ", ".join(p.name for p in critical_locked)
            )

    bin_path.mkdir(parents=True, exist_ok=True)


def binarize() -> None:
    _configure_console_utf8()

    # ดักจับ --reset ทั้งหมด (ป้องกันกรณีสคริปต์เรียกส่ง --reset ซ้ำ)
    is_reset = False
    while '--reset' in sys.argv:
        is_reset = True
        sys.argv.remove('--reset')

    from utils.hparams import hparams, set_hparams

    set_hparams()

    try:
        if is_reset:
            binary_dir = hparams.get("binary_data_dir")
            if binary_dir:
                bin_path = _resolve_safe_binary_dir(str(binary_dir))
                if bin_path.exists():
                    log_bilingual(
                        f"ระบบกำลังล้างข้อมูลเก่าในโฟลเดอร์: {bin_path}",
                        f"System is clearing old data in: {bin_path}",
                    )
                safe_clear_binary_dir(bin_path)
                log_bilingual(
                    "ล้างโฟลเดอร์และเตรียมพื้นที่สำหรับ Binarize เสร็จสิ้น",
                    "Folder cleared and space prepared successfully",
                )

        binarizer_cls_path = str(hparams.get("binarizer_cls") or "").strip()
        if not binarizer_cls_path or "." not in binarizer_cls_path:
            raise ValueError(
                f"binarizer_cls ไม่ถูกต้องใน config / Invalid binarizer_cls: {binarizer_cls_path!r}"
            )

        pkg, cls_name = binarizer_cls_path.rsplit(".", 1)
        module = importlib.import_module(pkg)
        binarizer_cls = getattr(module, cls_name)

        log_bilingual(
            f"เริ่มกระบวนการเตรียมข้อมูล: {binarizer_cls.__name__}",
            f"Starting Binarizer: {binarizer_cls.__name__}",
        )

        binarizer_cls().process()

        log_bilingual(
            "กระบวนการ Binarize เสร็จสิ้นอย่างสมบูรณ์",
            "Binarize process completed successfully.",
        )

    except KeyboardInterrupt:
        log_bilingual(
            "หยุดกระบวนการ Binarize โดยผู้ใช้",
            "Binarize process interrupted by user.",
        )
        sys.exit(130)
    except Exception as e:
        log_bilingual(
            f"ข้อผิดพลาดร้ายแรงระหว่างกระบวนการ Binarize: {e}",
            f"Fatal error during Binarization: {e}",
        )
        traceback.print_exc()
        sys.exit(1)
    finally:
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass


if __name__ == '__main__':
    binarize()