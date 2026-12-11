# ==============================================================================
# Date: 05/11/2026 (พ.ศ. 2569)
# File Name: train.py
# Version: 1.4
# Location: scripts/train.py
# Credit: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#         [ Original by DiffSinger Project ]
# Description: Added fallback parameter injection for 'max_val_batch_frames' to ensure zero-defect task initialization.
# ==============================================================================
import importlib
import os
import sys
import traceback
from pathlib import Path

root_dir = Path(__file__).parent.parent.resolve()
os.environ['PYTHONPATH'] = str(root_dir)
sys.path.insert(0, str(root_dir))

os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '1'  # Prevent unacceptable slowdowns when using 16 precision

from utils.hparams import set_hparams, hparams

def log_bilingual(th, en):
    """แสดงผลข้อความ 2 ภาษาตามกฎของ DELTA SYNTH"""
    print(f"[TH] {th}\n[EN] {en}", flush=True)

# 1. โหลดการตั้งค่าทั้งหมด
set_hparams()

# 2. [DELTA SYNTH] ระบบ Guard & Fallback เพื่อป้องกัน KeyError และเพิ่มประสิทธิภาพการเทรน
if 'max_val_batch_frames' not in hparams:
    fallback_val = hparams.get('max_batch_frames', 80000)
    hparams['max_val_batch_frames'] = fallback_val
    log_bilingual(
        f"คำเตือน: ไม่พบ 'max_val_batch_frames' ใน config ระบบปรับใช้ค่าอ้างอิงเป็น: {fallback_val}",
        f"Warning: 'max_val_batch_frames' not found in config. Auto-fallback applied with value: {fallback_val}"
    )

import gc
import torch
from utils.hybrid_engine import configure_hybrid_runtime

configure_hybrid_runtime(hparams, log_fn=log_bilingual)

if not hparams.get('nccl_p2p', True):
    log_bilingual("กำลังปิดใช้งาน NCCL P2P", "Disabling NCCL P2P")
    os.environ['NCCL_P2P_DISABLE'] = '1'

def _is_cuda_oom(exc: Exception) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return 'out of memory' in msg or 'cuda error' in msg or 'cublas' in msg

def run_task():
    assert hparams.get('task_cls', '') != '', "| [ERROR] 'task_cls' is not specified."
    pkg = ".".join(hparams["task_cls"].split(".")[:-1])
    cls_name = hparams["task_cls"].split(".")[-1]
    task_cls = getattr(importlib.import_module(pkg), cls_name)

    allow_fallback = bool(hparams.get('hybrid_cpu_fallback_on_oom', True))
    max_gpu_retries = 2
    gpu_retry = 0

    while True:
        try:
            log_bilingual(
                f"เริ่มต้นกระบวนการฝึกสอนโมเดล (Training): {cls_name} [Accelerator={hparams.get('pl_trainer_accelerator')}]",
                f"Starting training task: {cls_name} [Accelerator={hparams.get('pl_trainer_accelerator')}]"
            )
            task_cls.start()
            break
        except Exception as e:
            if allow_fallback and torch.cuda.is_available() and hparams.get('pl_trainer_accelerator') != 'cpu' and _is_cuda_oom(e):
                gc.collect()
                torch.cuda.empty_cache()

                if gpu_retry < max_gpu_retries and int(hparams.get('max_batch_frames', 50000)) > 8000:
                    gpu_retry += 1
                    old_frames = int(hparams.get('max_batch_frames', 50000))
                    new_frames = max(6000, old_frames // 2)
                    hparams['max_batch_frames'] = new_frames
                    hparams['accumulate_grad_batches'] = int(hparams.get('accumulate_grad_batches', 1)) * 2
                    log_bilingual(
                        f"พบ GPU VRAM เต็ม (ครั้งที่ {gpu_retry}/{max_gpu_retries}) ระบบปรับสมดุลอัตโนมัติ: max_batch_frames={new_frames}, accumulate_grad_batches={hparams['accumulate_grad_batches']} และเทรนต่อจาก Checkpoint ล่าสุด",
                        f"GPU OOM detected (retry {gpu_retry}/{max_gpu_retries}). Auto-rebalancing: max_batch_frames={new_frames}, accumulate_grad_batches={hparams['accumulate_grad_batches']} and resuming from latest checkpoint."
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
                log_bilingual(
                    f"GPU ไม่สามารถประมวลผลต่อได้ ระบบสลับไปใช้ CPU ({cpu_cnt} คอร์) ทำงานต่อจาก Checkpoint ล่าสุดจนกว่าจะเสร็จสมบูรณ์",
                    f"GPU exhausted. Seamlessly handing off to CPU ({cpu_cnt} cores) from latest checkpoint until completion."
                )
                continue

            log_bilingual(f"ข้อผิดพลาดร้ายแรงระหว่างกระบวนการฝึกสอน: {e}",
                          f"Fatal error during training task: {e}")
            traceback.print_exc()
            sys.exit(-1)

if __name__ == '__main__':
    run_task()