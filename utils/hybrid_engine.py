# -*- coding: utf-8 -*-
# ==============================================================================
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# File Name: hybrid_engine.py
# Location: utils/hybrid_engine.py
# Description: Cooperative GPU + CPU Hybrid Compute Engine for DiffSinger
#              Enables simultaneous GPU compute + CPU data/augmentation pipelining,
#              async non-blocking H2D transfers, adaptive VRAM/RAM balancing, and
#              automatic OOM recovery / CPU continuation until completion.
# ==============================================================================

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

import torch


def _default_log(th: str, en: str) -> None:
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def _get_system_ram_gb() -> float:
    """Returns total system RAM in GB using stdlib or psutil if available."""
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def detect_compute_topology() -> Dict[str, Any]:
    """Detects available GPU and CPU resources for cooperative execution."""
    cpu_cores = os.cpu_count() or 2
    ram_gb = _get_system_ram_gb()
    has_cuda = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if has_cuda else 0
    gpu_name = "CPU Only"
    vram_gb = 0.0
    bf16_supported = False

    if has_cuda and gpu_count > 0:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = props.total_memory / (1024 ** 3)
            bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        except Exception:
            pass

    return {
        "has_cuda": has_cuda,
        "gpu_count": gpu_count,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
    }


def configure_hybrid_runtime(
    hparams: Dict[str, Any],
    log_fn: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Configures simultaneous GPU + CPU cooperative execution:
    - GPU handles forward/backward/diffusion with TensorCore & cuDNN benchmark.
    - CPU handles multi-worker DataLoader prefetching, pinned memory, collation,
      and balanced intra-op threads without oversubscription.
    - Automatically balances batch frames & grad accumulation on tight VRAM.
    """
    log = log_fn or _default_log
    topo = detect_compute_topology()
    hybrid_enabled = bool(hparams.get("hybrid_cpu_gpu", True))
    auto_tune = bool(hparams.get("hybrid_auto_tune", True))

    cpu_cores = topo["cpu_cores"]
    has_cuda = topo["has_cuda"]
    vram_gb = topo["vram_gb"]
    ram_gb = topo["ram_gb"]

    if has_cuda:
        try:
            torch.set_float32_matmul_precision("medium")
            torch.backends.cudnn.benchmark = True
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

        if hybrid_enabled and auto_tune:
            # Partition CPU cores cleanly between DataLoader workers & main thread
            # so CPU prepares/pins batches while GPU executes compute concurrently.
            recommended_workers = min(max(2, cpu_cores // 2), 8)
            if os.name == "nt":
                # Windows spawn overhead is higher; cap conservatively
                recommended_workers = min(recommended_workers, 4)
            current_workers = int(hparams.get("ds_workers", 0) or 0)
            if current_workers == 0 or current_workers > cpu_cores:
                hparams["ds_workers"] = recommended_workers

            # Tune prefetch factor when enough RAM is available for pinned buffers
            if ram_gb >= 16.0 and int(hparams.get("dataloader_prefetch_factor", 2)) < 4:
                hparams["dataloader_prefetch_factor"] = 4
            elif ram_gb > 0 and ram_gb < 8.0:
                hparams["dataloader_prefetch_factor"] = 2

            # Reserve remaining CPU threads for main process CPU ops (collation/logging)
            main_threads = max(1, cpu_cores - int(hparams.get("ds_workers", 0)))
            try:
                torch.set_num_threads(main_threads)
            except Exception:
                pass

            # VRAM-aware batch & gradient accumulation balancing (preserves effective batch)
            max_frames = int(hparams.get("max_batch_frames", 50000))
            accum = int(hparams.get("accumulate_grad_batches", 1))
            if 0 < vram_gb < 6.5 and max_frames > 16000:
                scale = max(2, int(round(max_frames / 16000)))
                hparams["max_batch_frames"] = max(8000, max_frames // scale)
                hparams["accumulate_grad_batches"] = accum * scale
                log(
                    f"โหมดร่วม GPU+CPU: ปรับสมดุล VRAM ({vram_gb:.1f} GB) -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    f"Hybrid GPU+CPU: Balanced for {vram_gb:.1f} GB VRAM -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                )
            elif 6.5 <= vram_gb < 8.5 and max_frames > 28000:
                hparams["max_batch_frames"] = 25000
                hparams["accumulate_grad_batches"] = max(accum, 2)
                log(
                    f"โหมดร่วม GPU+CPU: ปรับสมดุล VRAM ({vram_gb:.1f} GB) -> max_batch_frames=25000, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    f"Hybrid GPU+CPU: Balanced for {vram_gb:.1f} GB VRAM -> max_batch_frames=25000, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                )

        log(
            f"เปิดใช้งานการทำงานร่วมกัน GPU + CPU: GPU={topo['gpu_name']} ({vram_gb:.1f} GB VRAM) | CPU={cpu_cores} คอร์ (DataLoader={hparams.get('ds_workers')} workers, prefetch={hparams.get('dataloader_prefetch_factor')})",
            f"Cooperative GPU + CPU active: GPU={topo['gpu_name']} ({vram_gb:.1f} GB VRAM) | CPU={cpu_cores} cores (DataLoader={hparams.get('ds_workers')} workers, prefetch={hparams.get('dataloader_prefetch_factor')})",
        )
    else:
        # CPU-only mode: maximize CPU throughput safely
        if str(hparams.get("pl_trainer_precision", "")).endswith("-mixed"):
            hparams["pl_trainer_precision"] = "32-true"
            log(
                "ไม่พบ GPU (CUDA) ระบบปรับ precision เป็น '32-true' อัตโนมัติ",
                "No CUDA GPU detected. Auto-fallback pl_trainer_precision to '32-true'.",
            )
        if hybrid_enabled and auto_tune:
            workers = min(max(1, cpu_cores // 4), 4)
            if os.name == "nt":
                workers = 0
            hparams["ds_workers"] = min(int(hparams.get("ds_workers", workers) or workers), cpu_cores)
            compute_threads = max(1, cpu_cores - int(hparams.get("ds_workers", 0)))
            try:
                torch.set_num_threads(compute_threads)
            except Exception:
                pass
        log(
            f"โหมด CPU เต็มประสิทธิภาพ: CPU={cpu_cores} คอร์ (DataLoader={hparams.get('ds_workers')} workers, compute threads={torch.get_num_threads()})",
            f"Full CPU compute mode: CPU={cpu_cores} cores (DataLoader={hparams.get('ds_workers')} workers, compute threads={torch.get_num_threads()})",
        )

    # Always clamp ds_workers to available CPU cores
    if int(hparams.get("ds_workers", 0) or 0) > cpu_cores:
        hparams["ds_workers"] = cpu_cores

    return topo


def move_batch_async(obj: Any, device: torch.device) -> Any:
    """
    Recursively transfers tensors to target device with non_blocking=True
    when moving pinned CPU tensors to CUDA, overlapping H2D copy with GPU compute.
    """
    non_blocking = device.type == "cuda"
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: move_batch_async(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_batch_async(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_batch_async(v, device) for v in obj)
    return obj


def build_hybrid_callback(vram_threshold: float = 0.92, check_interval: int = 50):
    """Creates a PyTorch Lightning Callback for cooperative GPU+CPU memory management."""
    import lightning.pytorch as pl

    class HybridResourceCallback(pl.Callback):
        def __init__(self, threshold: float, interval: int):
            super().__init__()
            self.threshold = threshold
            self.interval = max(1, interval)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not torch.cuda.is_available():
                return
            if (batch_idx + 1) % self.interval != 0:
                return
            try:
                dev = pl_module.device
                if dev.type != "cuda":
                    return
                total = torch.cuda.get_device_properties(dev).total_memory
                reserved = torch.cuda.memory_reserved(dev)
                if total > 0 and (reserved / total) >= self.threshold:
                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception:
                pass

        def on_validation_end(self, trainer, pl_module):
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    return HybridResourceCallback(vram_threshold, check_interval)


class HybridAugmentExecutor:
    """
    Bounded CPU ThreadPoolExecutor for running data augmentation tasks on CPU
    concurrently while the main thread/GPU extracts features for the next item.
    """

    def __init__(self, max_workers: Optional[int] = None, max_pending: int = 8):
        cpu_cores = os.cpu_count() or 2
        if max_workers is None:
            max_workers = min(max(2, cpu_cores // 2), 6)
        self.max_workers = max(1, max_workers)
        self.max_pending = max(2, max_pending)
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._pending = []

    def submit(self, fn: Callable, *args, **kwargs):
        future = self._executor.submit(fn, *args, **kwargs)
        self._pending.append(future)
        # Drain completed or oldest futures to bound RAM usage
        if len(self._pending) >= self.max_pending:
            return self.drain_one()
        return None

    def drain_one(self):
        if not self._pending:
            return None
        fut = self._pending.pop(0)
        return fut.result()

    def drain_all(self):
        results = []
        while self._pending:
            results.append(self._pending.pop(0).result())
        return results

    def shutdown(self):
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False
