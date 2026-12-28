# ==============================================================================
# Date: 05/11/2026 (พ.ศ. 2569)
# File Name: train.py
# Version: 1.4
# Location: scripts/train.py
# Credit: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#         [ Original by DiffSinger Project ]
# Description: Added fallback parameter injection for 'max_val_batch_frames' to ensure zero-defect task initialization.
# ==============================================================================
import gc
import importlib
import multiprocessing
import os
import sys
from pathlib import Path

root_dir = Path(__file__).parent.parent.resolve()
os.environ['PYTHONPATH'] = str(root_dir)
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '1'  # Prevent unacceptable slowdowns when using 16 precision

import torch

from utils.bilingual_logger import (
    format_bilingual_error,
    log_exception,
    log_info,
    log_warn,
)
from utils.hparams import hparams, set_hparams
from utils.hybrid_engine import configure_hybrid_runtime

_NON_OOM_CUDA_MARKERS = (
    'device-side assert',
    'illegal memory access',
    'misaligned address',
    'no kernel image',
    'invalid device function',
    'invalid configuration argument',
    'cublas_status_execution_failed',
    'cublas_status_invalid_value',
    'cublas_status_not_initialized',
)

_CUDA_OOM_MARKERS = (
    'out of memory',
    'cublas_status_alloc_failed',
    'cudaerrormemoryallocation',
    'cuda_error_out_of_memory',
    'hip_error_out_of_memory',
    'not enough memory',
)


def _is_main_process() -> bool:
    """Returns True only in the primary process (False in spawned DataLoader/MP workers)."""
    try:
        return multiprocessing.current_process().name == 'MainProcess'
    except Exception:
        return True


def log_bilingual(th: str, en: str, *, code: str = 'DS-TRN-000') -> str:
    """Unified bilingual info log helper backed by utils.bilingual_logger."""
    return log_info(th, en, code=code)


def initialize_training_runtime(call_set_hparams: bool = True) -> bool:
    """Initialize hparams and hybrid hardware runtime ONLY inside the main process.

    Prevents spawned DataLoader workers from re-parsing CLI args, re-running
    hybrid auto-tuning, or duplicating startup logs.
    """
    if not _is_main_process():
        return False

    if call_set_hparams:
        set_hparams()

    if 'max_val_batch_frames' not in hparams or hparams['max_val_batch_frames'] is None:
        fallback_val = hparams.get('max_batch_frames', 80000)
        hparams['max_val_batch_frames'] = fallback_val
        log_warn(
            f"ไม่พบ 'max_val_batch_frames' ใน config ระบบปรับใช้ค่าอ้างอิงเป็น: {fallback_val}",
            f"'max_val_batch_frames' not found in config. Auto-fallback applied: {fallback_val}",
            code='DS-TRN-001',
            fix_th="สามารถระบุ max_val_batch_frames ในไฟล์ config เพื่อควบคุมขนาด batch ตอน validation",
            fix_en="Set 'max_val_batch_frames' explicitly in your config to control validation batch size.",
        )

    configure_hybrid_runtime(hparams)

    if not hparams.get('nccl_p2p', True):
        log_info("กำลังปิดใช้งาน NCCL P2P", "Disabling NCCL P2P", code='DS-TRN-002')
        os.environ['NCCL_P2P_DISABLE'] = '1'

    return True


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True strictly for CUDA/cuBLAS/HIP out-of-memory exceptions.

    Explicitly rejects non-OOM CUDA runtime failures such as device-side asserts
    or illegal memory accesses so bugs fail fast instead of triggering OOM retries.
    """
    oom_cls = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(oom_cls, type) and isinstance(exc, oom_cls):
        return True

    msg = str(exc).lower()
    if any(marker in msg for marker in _NON_OOM_CUDA_MARKERS):
        return False
    return any(marker in msg for marker in _CUDA_OOM_MARKERS)


def run_task():
    task_cls_path = hparams.get('task_cls', '')
    if not task_cls_path:
        raise ValueError(
            format_bilingual_error(
                "ไม่ได้ระบุค่า 'task_cls' ในไฟล์ตั้งค่า (config)",
                "'task_cls' is not specified in configuration.",
                code='DS-TRN-008',
                fix_th="ตรวจสอบว่า config สืบทอดจาก configs/acoustic.yaml หรือ configs/variance.yaml อย่างถูกต้อง",
                fix_en="Ensure your config inherits from configs/acoustic.yaml or configs/variance.yaml.",
            )
        )

    pkg = ".".join(task_cls_path.split(".")[:-1])
    cls_name = task_cls_path.split(".")[-1]
    task_cls = getattr(importlib.import_module(pkg), cls_name)

    allow_fallback = bool(hparams.get('hybrid_cpu_fallback_on_oom', True))
    max_gpu_retries = 2
    gpu_retry = 0

    while True:
        try:
            log_info(
                f"เริ่มต้นกระบวนการฝึกสอนโมเดล (Training): {cls_name} [Accelerator={hparams.get('pl_trainer_accelerator')}]",
                f"Starting training task: {cls_name} [Accelerator={hparams.get('pl_trainer_accelerator')}]",
                code='DS-TRN-004',
            )
            task_cls.start()
            break
        except Exception as e:
            if (
                allow_fallback
                and torch.cuda.is_available()
                and hparams.get('pl_trainer_accelerator') != 'cpu'
                and _is_cuda_oom(e)
            ):
                gc.collect()
                torch.cuda.empty_cache()

                current_frames = int(hparams.get('max_batch_frames', 50000) or 50000)
                if gpu_retry < max_gpu_retries and current_frames > 8000:
                    gpu_retry += 1
                    new_frames = max(6000, current_frames // 2)
                    hparams['max_batch_frames'] = new_frames
                    hparams['accumulate_grad_batches'] = int(hparams.get('accumulate_grad_batches', 1) or 1) * 2
                    log_warn(
                        f"พบ GPU VRAM เต็ม (ครั้งที่ {gpu_retry}/{max_gpu_retries}) ระบบปรับสมดุลอัตโนมัติ: max_batch_frames={new_frames}, accumulate_grad_batches={hparams['accumulate_grad_batches']} และเทรนต่อจาก Checkpoint ล่าสุด",
                        f"GPU OOM detected (retry {gpu_retry}/{max_gpu_retries}). Auto-rebalancing: max_batch_frames={new_frames}, accumulate_grad_batches={hparams['accumulate_grad_batches']} and resuming from latest checkpoint.",
                        code='DS-TRN-005',
                        fix_th="หากเกิดซ้ำบ่อย ให้ลดค่า max_batch_frames หรือ max_batch_size ใน config ถาวร",
                        fix_en="If OOM recurs, lower 'max_batch_frames' or 'max_batch_size' in your config.",
                    )
                    continue

                # Seamless CPU continuation from latest checkpoint so training finishes
                cpu_cnt = os.cpu_count() or 2
                hparams['pl_trainer_accelerator'] = 'cpu'
                hparams['pl_trainer_devices'] = 1
                hparams['pl_trainer_precision'] = '32-true'
                hparams['pl_trainer_strategy'] = {'name': 'auto'}
                hparams['ds_workers'] = min(int(hparams.get('ds_workers', 0) or 0), max(0, cpu_cnt // 4))
                try:
                    torch.set_num_threads(max(1, cpu_cnt - int(hparams['ds_workers'])))
                except Exception:
                    pass
                log_warn(
                    f"GPU ไม่สามารถประมวลผลต่อได้ ระบบสลับไปใช้ CPU ({cpu_cnt} คอร์) ทำงานต่อจาก Checkpoint ล่าสุดจนกว่าจะเสร็จสมบูรณ์",
                    f"GPU exhausted. Seamlessly handing off to CPU ({cpu_cnt} cores) from latest checkpoint until completion.",
                    code='DS-TRN-006',
                    fix_th="หากไม่ต้องการสลับไป CPU ให้ตั้งค่า hybrid_cpu_fallback_on_oom: false และลด max_batch_frames",
                    fix_en="Set 'hybrid_cpu_fallback_on_oom: false' and lower 'max_batch_frames' to keep training strictly on GPU.",
                )
                continue

            log_exception(
                e,
                "ข้อผิดพลาดร้ายแรงระหว่างกระบวนการฝึกสอนโมเดล",
                "Fatal error during training task",
                code='DS-TRN-007',
                fix_th="ตรวจสอบไฟล์ข้อมูล binary (spk_map/lang_map/train.data), พจนานุกรมโฟนีม, และค่า config ด้านบน",
                fix_en="Check your binary dataset files, phoneme dictionaries, speaker/language IDs, and config settings above.",
            )
            sys.exit(-1)


if __name__ == '__main__':
    if _is_main_process():
        initialize_training_runtime(call_set_hparams=True)
        run_task()