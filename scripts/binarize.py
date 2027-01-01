# ==============================================================================
# Date: 05/11/2026 (พ.ศ. 2569)
# File Name: binarize.py
# Version: 1.5
# Location: scripts/binarize.py
# Credit: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#         [ Original by DiffSinger Project ]
# Description: Intercept --reset flag to clear binary_data_dir automatically, 
#              integrated robust memory safety, and bilingual logging.
# ==============================================================================
import gc
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
_existing_pythonpath = os.environ.get('PYTHONPATH', '')
_pythonpath_parts = [p for p in _existing_pythonpath.split(os.pathsep) if p]
if str(root_dir) not in _pythonpath_parts:
    os.environ['PYTHONPATH'] = (
        f"{root_dir}{os.pathsep}{_existing_pythonpath}" if _existing_pythonpath else str(root_dir)
    )
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from utils.bilingual_logger import (
    format_bilingual_error,
    log_error,
    log_exception,
    log_info,
    log_ok,
    log_warn,
)
from utils.hparams import hparams, set_hparams


def log_bilingual(th, en):
    """แสดงผลข้อความ 2 ภาษาตามกฎของ DELTA SYNTH"""
    return log_info(th, en)


def _ensure_required_modules():
    """ตรวจสอบและติดตั้งโมดูลสำคัญ (เช่น h5py) อัตโนมัติหากยังไม่มีใน Python ที่ใช้งานอยู่"""
    for mod_name, pip_name in [("h5py", "h5py")]:
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            log_warn(
                f"ไม่พบไลบรารี '{mod_name}' ในสภาพแวดล้อม Python ปัจจุบัน ({sys.executable}) กำลังติดตั้งให้อัตโนมัติ...",
                f"Missing '{mod_name}' in current Python environment ({sys.executable}). Auto-installing...",
                code="DS-BIN-012",
            )
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
                importlib.invalidate_caches()
                importlib.import_module(mod_name)
                log_ok(
                    f"ติดตั้ง '{mod_name}' สำเร็จแล้ว! กำลังดำเนินการ Binarize ต่อ...",
                    f"Successfully installed '{mod_name}'! Continuing binarization...",
                )
            except Exception as install_err:
                log_error(
                    f"ติดตั้ง '{mod_name}' อัตโนมัติไม่สำเร็จ ({install_err})",
                    f"Auto-install of '{mod_name}' failed ({install_err}).",
                    code="DS-BIN-013",
                    fix_th=f'รันคำสั่งติดตั้งด้วยตนเอง: "{sys.executable}" -m pip install {pip_name}',
                    fix_en=f'Run manually: "{sys.executable}" -m pip install {pip_name}',
                )
                sys.exit(1)


def binarize():
    _ensure_required_modules()
    # ดักจับคำสั่ง --reset เพื่อล้างข้อมูลเก่า
    is_reset = False
    if '--reset' in sys.argv:
        is_reset = True
        # นำออกเพื่อใช้สำหรับการจัดการโฟลเดอร์โดยเฉพาะ ป้องกันการทำงานซ้อนทับกับพารามิเตอร์อื่น
        sys.argv.remove('--reset')

    # โหลดการตั้งค่าหลักจาก config
    set_hparams()

    try:
        # จัดการล้างโฟลเดอร์เป้าหมายเมื่อผู้ใช้งานต้องการรีเซ็ตข้อมูล (Zero-Defect Logic)
        if is_reset:
            binary_dir = hparams.get("binary_data_dir")
            if binary_dir:
                bin_path = Path(binary_dir).resolve()
                if bin_path.exists():
                    log_info(
                        f"ระบบกำลังล้างข้อมูลเก่าในโฟลเดอร์: {bin_path}",
                        f"System is clearing old data in: {bin_path}",
                    )
                    shutil.rmtree(bin_path)
                bin_path.mkdir(parents=True, exist_ok=True)
                log_ok(
                    "ล้างโฟลเดอร์และเตรียมพื้นที่สำหรับ Binarize เสร็จสิ้น",
                    "Folder cleared and space prepared successfully.",
                )

        binarizer_cls_path = hparams.get("binarizer_cls")
        if not binarizer_cls_path:
            raise ValueError(
                format_bilingual_error(
                    "ไม่พบค่า binarizer_cls ใน hparams",
                    "binarizer_cls is not defined in hparams.",
                    code="DS-BIN-014",
                    fix_th="ตรวจสอบไฟล์ config ว่าได้สืบทอด configs/acoustic.yaml หรือ configs/variance.yaml และกำหนด binarizer_cls ไว้แล้ว",
                    fix_en="Verify your config inherits configs/acoustic.yaml or configs/variance.yaml and defines binarizer_cls.",
                )
            )

        pkg = ".".join(binarizer_cls_path.split(".")[:-1])
        cls_name = binarizer_cls_path.split(".")[-1]

        module = importlib.import_module(pkg)
        binarizer_cls = getattr(module, cls_name)

        log_info(
            f"เริ่มกระบวนการเตรียมข้อมูล: {binarizer_cls.__name__}",
            f"Starting Binarizer: {binarizer_cls.__name__}",
        )

        # ประมวลผลข้อมูล Binarize
        binarizer_cls().process()

        log_ok(
            "กระบวนการ Binarize เสร็จสิ้นอย่างสมบูรณ์",
            "Binarize process completed successfully.",
        )

    except Exception as e:
        log_exception(
            e,
            "ข้อผิดพลาดร้ายแรงระหว่างกระบวนการ Binarize",
            "Fatal error during Binarization",
            code="DS-BIN-011",
            fix_th="ตรวจสอบรายละเอียดข้อผิดพลาดและ Traceback ด้านบน หากเกิดจากการรันหลาย worker ลองตั้งค่า binarization_args.num_workers=0",
            fix_en="Review the error details and traceback above. If multiprocessing failed, try setting binarization_args.num_workers=0.",
        )
        sys.exit(1)
    finally:
        # คืนพื้นที่หน่วยความจำอย่างเคร่งครัดตามมาตรฐาน
        gc.collect()


if __name__ == '__main__':
    binarize()