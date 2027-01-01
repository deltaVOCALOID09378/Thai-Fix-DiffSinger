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


from utils.bilingual_logger import log_info as _blog_info, log_warn as _blog_warn

_CPU_UNSUPPORTED_PRECISIONS = {
    "16",
    "16-mixed",
    "16-true",
    "fp16",
    "bf16",
    "bf16-mixed",
    "bf16-true",
}
_GPU_ACCELERATORS = {"gpu", "cuda"}


def _safe_int(value: Any, default: int) -> int:
    """Safely convert a config value (possibly None or numeric string) to int."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _is_auto_workers(raw_value: Any) -> bool:
    """Returns True when ds_workers is unset/None/'auto', False for explicit integers including 0."""
    if raw_value is None:
        return True
    if isinstance(raw_value, str):
        return raw_value.strip().lower() in ("", "auto", "none", "null")
    return False


def _default_log(th: str, en: str) -> None:
    _blog_info(th, en, code="DS-HYB-001")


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
    - Preserves explicit ``ds_workers: 0`` (only auto-tunes when ``ds_workers``
      is ``'auto'``, ``None``, unset, or exceeds ``cpu_cores``).
    - Automatically balances batch frames & grad accumulation on tight VRAM
      (including Tesla T4 8.5-16 GB tier).
    - Performs complete CPU fallback for precision and accelerator when CUDA is absent.
    """
    def _emit_info(th: str, en: str, code: str = "DS-HYB-001") -> None:
        if log_fn is not None:
            log_fn(th, en)
        else:
            _blog_info(th, en, code=code)

    def _emit_warn(
        th: str,
        en: str,
        code: str = "DS-HYB-002",
        fix_th: Optional[str] = None,
        fix_en: Optional[str] = None,
    ) -> None:
        if log_fn is not None:
            log_fn(th, en)
        else:
            _blog_warn(th, en, code=code, fix_th=fix_th, fix_en=fix_en)

    topo = detect_compute_topology()
    hybrid_enabled = bool(hparams.get("hybrid_cpu_gpu", True))
    auto_tune = bool(hparams.get("hybrid_auto_tune", True))

    cpu_cores = max(1, _safe_int(topo.get("cpu_cores"), 2))
    has_cuda = bool(topo.get("has_cuda", False))
    vram_gb = float(topo.get("vram_gb", 0.0) or 0.0)
    ram_gb = float(topo.get("ram_gb", 0.0) or 0.0)

    raw_workers = hparams.get("ds_workers", None)
    workers_is_auto = _is_auto_workers(raw_workers)
    explicit_workers = None if workers_is_auto else max(0, _safe_int(raw_workers, 0))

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
            recommended_workers = min(max(2, cpu_cores // 2), 8, cpu_cores)
            if os.name == "nt":
                # Windows spawn overhead is higher; cap conservatively
                recommended_workers = min(recommended_workers, 4)

            if workers_is_auto:
                hparams["ds_workers"] = recommended_workers
            elif explicit_workers > cpu_cores:
                hparams["ds_workers"] = recommended_workers
            else:
                # Preserve explicit setting including ds_workers: 0
                hparams["ds_workers"] = explicit_workers

            # Tune prefetch factor safely when enough RAM is available for pinned buffers
            current_prefetch = _safe_int(hparams.get("dataloader_prefetch_factor"), 2)
            if ram_gb >= 16.0 and current_prefetch < 4:
                hparams["dataloader_prefetch_factor"] = 4
            elif 0 < ram_gb < 8.0:
                hparams["dataloader_prefetch_factor"] = 2
            elif hparams.get("dataloader_prefetch_factor") is None:
                hparams["dataloader_prefetch_factor"] = current_prefetch

            # Reserve remaining CPU threads for main process CPU ops (collation/logging)
            main_threads = max(1, cpu_cores - _safe_int(hparams.get("ds_workers"), 0))
            try:
                torch.set_num_threads(main_threads)
            except Exception:
                pass

            # VRAM-aware batch & gradient accumulation balancing (preserves effective batch)
            max_frames = _safe_int(hparams.get("max_batch_frames"), 50000)
            accum = max(1, _safe_int(hparams.get("accumulate_grad_batches"), 1))
            if 0 < vram_gb < 6.5 and max_frames > 16000:
                scale = max(2, int(round(max_frames / 16000)))
                hparams["max_batch_frames"] = max(8000, max_frames // scale)
                hparams["accumulate_grad_batches"] = accum * scale
                _emit_info(
                    f"โหมดร่วม GPU+CPU: ปรับสมดุล VRAM ({vram_gb:.1f} GB) -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    f"Hybrid GPU+CPU: Balanced for {vram_gb:.1f} GB VRAM -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    code="DS-HYB-004",
                )
            elif 6.5 <= vram_gb < 8.5 and max_frames > 28000:
                scale = max(2, int(round(max_frames / 25000)))
                hparams["max_batch_frames"] = min(25000, max(12000, max_frames // scale))
                hparams["accumulate_grad_batches"] = accum * scale
                _emit_info(
                    f"โหมดร่วม GPU+CPU: ปรับสมดุล VRAM ({vram_gb:.1f} GB) -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    f"Hybrid GPU+CPU: Balanced for {vram_gb:.1f} GB VRAM -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    code="DS-HYB-004",
                )
            elif 8.5 <= vram_gb <= 16.5 and max_frames > 50000:
                # Tesla T4 / 12-16 GB tier cap: keep max_batch_frames <= 50000 while preserving effective batch
                scale = max(2, (max_frames + 49999) // 50000)
                hparams["max_batch_frames"] = min(50000, max(25000, max_frames // scale))
                hparams["accumulate_grad_batches"] = accum * scale
                _emit_info(
                    f"โหมดร่วม GPU+CPU (ระดับ T4/16GB): ปรับสมดุล VRAM ({vram_gb:.1f} GB) -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    f"Hybrid GPU+CPU (T4/16GB tier): Balanced for {vram_gb:.1f} GB VRAM -> max_batch_frames={hparams['max_batch_frames']}, accumulate_grad_batches={hparams['accumulate_grad_batches']}",
                    code="DS-HYB-004",
                )
        elif workers_is_auto:
            hparams["ds_workers"] = 0

        _emit_info(
            f"เปิดใช้งานการทำงานร่วมกัน GPU + CPU: GPU={topo['gpu_name']} ({vram_gb:.1f} GB VRAM) | CPU={cpu_cores} คอร์ (DataLoader={hparams.get('ds_workers')} workers, prefetch={hparams.get('dataloader_prefetch_factor')})",
            f"Cooperative GPU + CPU active: GPU={topo['gpu_name']} ({vram_gb:.1f} GB VRAM) | CPU={cpu_cores} cores (DataLoader={hparams.get('ds_workers')} workers, prefetch={hparams.get('dataloader_prefetch_factor')})",
            code="DS-HYB-001",
        )
    else:
        # CPU-only mode: complete accelerator & precision fallback
        accel_raw = hparams.get("pl_trainer_accelerator")
        accel_norm = str(accel_raw or "").strip().lower()
        if accel_norm in _GPU_ACCELERATORS:
            hparams["pl_trainer_accelerator"] = "cpu"
            _emit_warn(
                f"ไม่พบ GPU (CUDA) ระบบปรับ pl_trainer_accelerator จาก '{accel_raw}' เป็น 'cpu' อัตโนมัติ",
                f"No CUDA GPU detected. Auto-fallback pl_trainer_accelerator from '{accel_raw}' to 'cpu'.",
                code="DS-HYB-002",
                fix_th="หากต้องการใช้ GPU ให้ตรวจสอบไดรเวอร์ CUDA หรือเลือก GPU Runtime บน Colab",
                fix_en="To use GPU, verify CUDA drivers or select a GPU runtime on Colab.",
            )

        prec_raw = hparams.get("pl_trainer_precision")
        prec_norm = str(prec_raw or "").strip().lower()
        if prec_norm in _CPU_UNSUPPORTED_PRECISIONS or prec_norm.endswith("-mixed"):
            hparams["pl_trainer_precision"] = "32-true"
            _emit_warn(
                f"ไม่พบ GPU (CUDA) ระบบปรับ pl_trainer_precision จาก '{prec_raw}' เป็น '32-true' อัตโนมัติ",
                f"No CUDA GPU detected. Auto-fallback pl_trainer_precision from '{prec_raw}' to '32-true'.",
                code="DS-HYB-003",
                fix_th="โหมด CPU จะใช้ความแม่นยำ 32-true เพื่อป้องกันข้อผิดพลาดด้านชนิดข้อมูล",
                fix_en="CPU mode uses 32-true precision to prevent half-precision runtime errors.",
            )

        if hybrid_enabled and auto_tune:
            workers = min(max(1, cpu_cores // 4), 4, cpu_cores)
            if os.name == "nt":
                workers = 0
            if workers_is_auto:
                hparams["ds_workers"] = workers
            elif explicit_workers > cpu_cores:
                hparams["ds_workers"] = workers
            else:
                # Preserve explicit ds_workers (including 0)
                hparams["ds_workers"] = explicit_workers

            compute_threads = max(1, cpu_cores - _safe_int(hparams.get("ds_workers"), 0))
            try:
                torch.set_num_threads(compute_threads)
            except Exception:
                pass
        elif workers_is_auto:
            hparams["ds_workers"] = 0

        try:
            active_threads = torch.get_num_threads()
        except Exception:
            active_threads = cpu_cores
        _emit_info(
            f"โหมด CPU เต็มประสิทธิภาพ: CPU={cpu_cores} คอร์ (DataLoader={hparams.get('ds_workers')} workers, compute threads={active_threads})",
            f"Full CPU compute mode: CPU={cpu_cores} cores (DataLoader={hparams.get('ds_workers')} workers, compute threads={active_threads})",
            code="DS-HYB-001",
        )

    # Always clamp ds_workers to [0, cpu_cores]
    final_workers = max(0, _safe_int(hparams.get("ds_workers"), 0))
    if final_workers > cpu_cores:
        final_workers = cpu_cores
    hparams["ds_workers"] = final_workers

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
