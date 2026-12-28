import os
import queue
import re
from typing import Any, Iterable, Optional

try:
    from torch.multiprocessing import current_process, get_context
except ModuleNotFoundError:
    from multiprocessing import current_process, get_context

from utils.bilingual_logger import format_bilingual_error, log_exception

is_main_process = not bool(
    re.match(r'((.*Process)|(SyncManager)|(.*PoolWorker))-\d+', current_process().name)
)


def main_process_print(self, *args, sep=' ', end='\n', file=None):
    if is_main_process:
        print(self, *args, sep=sep, end=end, file=file)


def chunked_worker_run(map_func, args, results_queue=None, init_hparams=None):
    """Run map_func over a worker's chunk of args, hydrating utils.hparams.hparams in-place."""
    if init_hparams is not None:
        from utils.hparams import hparams
        hparams.clear()
        hparams.update(init_hparams)

    for a in args:
        # noinspection PyBroadException
        try:
            res = map_func(*a)
            if results_queue is not None:
                results_queue.put(res)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            log_exception(
                exc,
                "เกิดข้อผิดพลาดใน worker ขณะประมวลผลรายการ (ระบบจะข้ามรายการนี้)",
                "Worker encountered an error while processing an item (item will be skipped)",
                code="DS-MP-002",
                fix_th="ตรวจสอบ Traceback ด้านล่าง และตรวจสอบไฟล์เสียง พารามิเตอร์ config หรือหน่วยความจำที่เกี่ยวข้อง",
                fix_en="Inspect the traceback below and verify the corresponding audio file, config parameters, or memory usage.",
            )
            if results_queue is not None:
                results_queue.put(None)


def _cleanup_workers(workers, completed: bool) -> None:
    """Safely join, terminate (if hung/aborted), and close all worker processes."""
    for worker in workers:
        try:
            if not completed and worker.is_alive():
                worker.terminate()
                worker.join(timeout=3.0)
            elif worker.is_alive():
                worker.join(timeout=5.0)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=3.0)
            else:
                worker.join(timeout=1.0)
        except Exception:
            pass
        finally:
            try:
                worker.close()
            except Exception:
                pass


def chunked_multiprocess_run(
    map_func,
    args: Iterable[Any],
    num_workers: Optional[int] = None,
    ordered: bool = True,
    init_str: str = 'multiprocess',
    q_max_size: int = 1000,
    init_hparams: Optional[dict] = None,
    start_method: str = 'spawn',
):
    """Execute map_func across spawned worker processes with hparams sync and deadlock protection."""
    del init_str  # Kept for API compatibility with upstream callers.

    if not isinstance(args, (list, tuple)):
        args = list(args)
    num_jobs = len(args)
    if num_jobs == 0:
        return

    if num_workers is None:
        num_workers = os.cpu_count() or 1
    num_workers = max(1, min(int(num_workers), num_jobs))
    q_maxsize = max(1, int(q_max_size) // num_workers)

    if init_hparams is None:
        try:
            from utils.hparams import hparams as _global_hparams
            if _global_hparams:
                init_hparams = dict(_global_hparams)
        except Exception:
            init_hparams = None

    ctx = get_context(start_method)
    poll_timeout = 0.5
    workers = []
    completed = False

    with ctx.Manager() as manager:
        try:
            if ordered:
                queues = [manager.Queue(maxsize=q_maxsize) for _ in range(num_workers)]
                for i in range(num_workers):
                    worker = ctx.Process(
                        target=chunked_worker_run,
                        args=(map_func, args[i::num_workers], queues[i], init_hparams),
                        daemon=True,
                    )
                    workers.append(worker)
                    worker.start()

                for i in range(num_jobs):
                    w_idx = i % num_workers
                    q = queues[w_idx]
                    w = workers[w_idx]
                    while True:
                        try:
                            item = q.get(timeout=poll_timeout)
                            break
                        except queue.Empty:
                            if not w.is_alive():
                                try:
                                    item = q.get_nowait()
                                    break
                                except queue.Empty:
                                    raise RuntimeError(
                                        format_bilingual_error(
                                            f"โปรเซสลูก (Worker #{w_idx}) หยุดทำงานกะทันหันก่อนส่งผลลัพธ์ครบ (exitcode={w.exitcode})",
                                            f"Multiprocessing worker #{w_idx} exited unexpectedly before finishing its queue (exitcode={w.exitcode}).",
                                            code="DS-MP-001",
                                            fix_th="อาจเกิดจากหน่วยความจำ RAM/VRAM ไม่เพียงพอ (OOM) หรือการ serialize ไม่สำเร็จ ลองลด binarization_args.num_workers เป็น 0 หรือ 1",
                                            fix_en="This may indicate RAM/VRAM OOM or a worker crash/unpickling error. Try setting binarization_args.num_workers to 0 or 1.",
                                        )
                                    )
                    yield item
            else:
                shared_queue = manager.Queue(maxsize=max(1, int(q_max_size)))
                for i in range(num_workers):
                    worker = ctx.Process(
                        target=chunked_worker_run,
                        args=(map_func, args[i::num_workers], shared_queue, init_hparams),
                        daemon=True,
                    )
                    workers.append(worker)
                    worker.start()

                for _ in range(num_jobs):
                    while True:
                        try:
                            item = shared_queue.get(timeout=poll_timeout)
                            break
                        except queue.Empty:
                            dead_error = [
                                (idx, w.exitcode)
                                for idx, w in enumerate(workers)
                                if not w.is_alive() and w.exitcode not in (None, 0)
                            ]
                            if dead_error or all(not w.is_alive() for w in workers):
                                try:
                                    item = shared_queue.get_nowait()
                                    break
                                except queue.Empty:
                                    exit_info = (
                                        ", ".join(f"#{idx}:{code}" for idx, code in dead_error)
                                        if dead_error
                                        else ", ".join(f"#{idx}:{w.exitcode}" for idx, w in enumerate(workers))
                                    )
                                    raise RuntimeError(
                                        format_bilingual_error(
                                            f"โปรเซสลูกหยุดทำงานกะทันหันก่อนส่งผลลัพธ์ครบ ({exit_info})",
                                            f"Multiprocessing worker(s) exited unexpectedly before all jobs completed ({exit_info}).",
                                            code="DS-MP-001",
                                            fix_th="อาจเกิดจากหน่วยความจำ RAM/VRAM ไม่เพียงพอ (OOM) ลองลด binarization_args.num_workers เป็น 0 หรือ 1",
                                            fix_en="This may indicate RAM/VRAM OOM or a worker crash. Try setting binarization_args.num_workers to 0 or 1.",
                                        )
                                    )
                    yield item

            completed = True
        finally:
            _cleanup_workers(workers, completed=completed)

