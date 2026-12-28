# -*- coding: utf-8 -*-
"""Track 2 (M2) unit tests: Training Runtime, Hybrid Engine, PyTorch 2.6+ Compat & Static Fixes.

Follows port-test-quality invariants:
- Drives real production functions/classes rather than mirror copies.
- Asserts exact call counts, exact key sets, exact values, and error codes.
- Works cleanly in both lightweight (pytest + pyyaml) and full PyTorch environments.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pathlib
import shutil
import subprocess
import sys
import types
from typing import Any, Dict, List

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


M2_OWNED_FILES = [
    "utils/__init__.py",
    "utils/hybrid_engine.py",
    "utils/training_utils.py",
    "basics/base_task.py",
    "training/variance_task.py",
    "training/acoustic_task.py",
    "scripts/train.py",
    "scripts/export.py",
    "scripts/drop_spk.py",
    "scripts/pack_singer_ckpt.py",
    "scripts/vocode.py",
    "modules/nsf_hifigan/models.py",
    "modules/hnsep/vr/__init__.py",
    "inference/dpm_solver_pytorch.py",
    "inference/uni_pc.py",
    "AutoDsDict.py",
    "dt_modules/autodsdict.py",
]

SAFE_TORCH_LOAD_CALLERS = [
    "utils/__init__.py",
    "basics/base_task.py",
    "modules/nsf_hifigan/models.py",
    "modules/hnsep/vr/__init__.py",
    "scripts/export.py",
    "scripts/drop_spk.py",
    "scripts/pack_singer_ckpt.py",
    "scripts/vocode.py",
]


def _install_ml_stubs_if_missing(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """Install minimal module stubs ONLY when torch/numpy/lightning/matplotlib are absent.

    Allows running real production code in lightweight CI (pytest + pyyaml) while
    transparently using the real libraries whenever installed.
    """
    state: Dict[str, Any] = {"stubbed": False}
    try:
        import torch  # noqa: F401
        import lightning.pytorch  # noqa: F401
        return state
    except ImportError:
        state["stubbed"] = True

    class _FakeOutOfMemoryError(RuntimeError):
        pass

    class _FakeTensor:
        def __init__(self, data):
            self.data = data

        def size(self, dim=0):
            if dim == 0:
                return len(self.data)
            return 1

        @property
        def shape(self):
            return (len(self.data),)

        @property
        def dtype(self):
            return "float32"

        @property
        def device(self):
            return "cpu"

        def __len__(self):
            return len(self.data)

        def __setitem__(self, idx, val):
            self.data[idx] = val

    class _FakeModule:
        pass

    # numpy stub
    if "numpy" not in sys.modules:
        np_mod = types.ModuleType("numpy")
        np_mod.int64 = int
        np_mod.array = lambda x, **kw: x
        np_mod.prod = lambda x: 1
        np_mod.isnan = lambda x: False
        monkeypatch.setitem(sys.modules, "numpy", np_mod)

    # torch stub hierarchy
    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = _FakeTensor
        torch_mod.LongTensor = lambda x: _FakeTensor(list(x))
        torch_mod.FloatTensor = lambda x: _FakeTensor(list(x))
        torch_mod.device = str
        torch_mod.full = lambda size, fill_value=0, **kw: _FakeTensor([fill_value] * size[0])
        torch_mod.load = lambda *a, **kw: {}
        torch_mod._num_threads = 2
        torch_mod.set_num_threads = lambda n: setattr(torch_mod, "_num_threads", n)
        torch_mod.get_num_threads = lambda: torch_mod._num_threads
        torch_mod.set_float32_matmul_precision = lambda mode: None

        cuda_mod = types.ModuleType("torch.cuda")
        cuda_mod.OutOfMemoryError = _FakeOutOfMemoryError
        cuda_mod.is_available = lambda: False
        cuda_mod.device_count = lambda: 0
        cuda_mod.empty_cache = lambda: None
        cuda_mod.is_bf16_supported = lambda: False
        torch_mod.cuda = cuda_mod

        backends_mod = types.ModuleType("torch.backends")
        backends_mod.cudnn = types.SimpleNamespace(benchmark=False, allow_tf32=False)
        backends_mod.cuda = types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        torch_mod.backends = backends_mod

        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = _FakeModule
        nn_mod.Parameter = object
        nn_func_mod = types.ModuleType("torch.nn.functional")
        nn_mod.functional = nn_func_mod
        torch_mod.nn = nn_mod

        import multiprocessing as _stdlib_mp

        mp_mod = types.ModuleType("torch.multiprocessing")
        mp_mod.set_sharing_strategy = lambda s: None
        mp_mod.current_process = _stdlib_mp.current_process
        mp_mod.get_context = _stdlib_mp.get_context
        torch_mod.multiprocessing = mp_mod

        optim_mod = types.ModuleType("torch.optim")
        optim_mod.Optimizer = object
        lr_mod = types.ModuleType("torch.optim.lr_scheduler")
        lr_mod.LambdaLR = object
        lr_mod.LRScheduler = object
        optim_mod.lr_scheduler = lr_mod
        torch_mod.optim = optim_mod

        dist_mod = types.ModuleType("torch.distributions")
        torch_mod.distributions = dist_mod

        utils_mod = types.ModuleType("torch.utils")
        data_mod = types.ModuleType("torch.utils.data")
        data_mod.Dataset = object

        class _FakeDataLoader:
            def __init__(self, dataset, **kwargs):
                self.dataset = dataset
                self.kwargs = kwargs
                self.num_workers = kwargs.get("num_workers", 0)
                self.persistent_workers = kwargs.get("persistent_workers", False)

        data_mod.DataLoader = _FakeDataLoader
        dist_data_mod = types.ModuleType("torch.utils.data.distributed")
        dist_data_mod.Sampler = object
        data_mod.distributed = dist_data_mod
        utils_mod.data = data_mod
        torch_mod.utils = utils_mod

        for name, mod in {
            "torch": torch_mod,
            "torch.cuda": cuda_mod,
            "torch.backends": backends_mod,
            "torch.nn": nn_mod,
            "torch.nn.functional": nn_func_mod,
            "torch.multiprocessing": mp_mod,
            "torch.optim": optim_mod,
            "torch.optim.lr_scheduler": lr_mod,
            "torch.distributions": dist_mod,
            "torch.utils": utils_mod,
            "torch.utils.data": data_mod,
            "torch.utils.data.distributed": dist_data_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

    # matplotlib stub
    if "matplotlib" not in sys.modules:
        mpl_mod = types.ModuleType("matplotlib")
        mpl_mod.use = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "matplotlib", mpl_mod)

    # torchmetrics stub
    if "torchmetrics" not in sys.modules:
        tm_mod = types.ModuleType("torchmetrics")
        tm_mod.Metric = type("Metric", (), {})
        tm_mod.MeanMetric = type("MeanMetric", (tm_mod.Metric,), {})
        monkeypatch.setitem(sys.modules, "torchmetrics", tm_mod)

    # lightning stub hierarchy
    if "lightning" not in sys.modules:
        def _rank_zero_only(fn):
            return fn

        _rank_zero_only.rank = 0

        class _FakeLightningModule:
            pass

        class _FakeTensorBoardLogger:
            def finalize(self, status: str) -> None:
                self._super_finalized = status

            def __getstate__(self):
                return dict(self.__dict__)

        class _FakeStrategy:
            pass

        class _FakeSingleDeviceStrategy(_FakeStrategy):
            def __init__(self, device="cpu", **kwargs):
                self.root_device = device
                self.kwargs = kwargs

        l_mod = types.ModuleType("lightning")
        pl_mod = types.ModuleType("lightning.pytorch")
        pl_mod.LightningModule = _FakeLightningModule
        pl_mod.Callback = object
        pl_mod.Trainer = object

        cb_mod = types.ModuleType("lightning.pytorch.callbacks")
        cb_mod.ModelCheckpoint = object
        cb_mod.TQDMProgressBar = object

        log_mod = types.ModuleType("lightning.pytorch.loggers")
        log_mod.TensorBoardLogger = _FakeTensorBoardLogger

        util_mod = types.ModuleType("lightning.pytorch.utilities")
        rz_mod = types.ModuleType("lightning.pytorch.utilities.rank_zero")
        rz_mod.rank_zero_info = lambda *a, **kw: None
        rz_mod.rank_zero_debug = lambda *a, **kw: None
        rz_mod.rank_zero_warn = lambda *a, **kw: None
        rz_mod.rank_zero_only = _rank_zero_only

        fab_mod = types.ModuleType("lightning.fabric")
        fab_log_mod = types.ModuleType("lightning.fabric.loggers")
        fab_tb_mod = types.ModuleType("lightning.fabric.loggers.tensorboard")
        fab_tb_mod._TENSORBOARD_AVAILABLE = False
        fab_util_mod = types.ModuleType("lightning.fabric.utilities")
        fab_dp_mod = types.ModuleType("lightning.fabric.utilities.device_parser")
        fab_dp_mod._determine_root_gpu_device = lambda devs: "cuda:0"

        acc_mod = types.ModuleType("lightning.pytorch.accelerators")
        acc_mod.AcceleratorRegistry = types.SimpleNamespace(available_accelerators=lambda: ["cpu"])
        acc_cuda_mod = types.ModuleType("lightning.pytorch.accelerators.cuda")
        acc_cuda_mod.CUDAAccelerator = type("CUDAAccelerator", (), {})
        acc_mps_mod = types.ModuleType("lightning.pytorch.accelerators.mps")
        acc_mps_mod.MPSAccelerator = type("MPSAccelerator", (), {})

        class _FakeStrategyRegistry(dict):
            def available_strategies(self):
                return list(self.keys())

            def remove(self, key):
                self.pop(key, None)

        strat_reg = _FakeStrategyRegistry(
            auto={"strategy": _FakeSingleDeviceStrategy, "init_params": {}},
            single_device={"strategy": _FakeSingleDeviceStrategy, "init_params": {}},
        )
        strat_mod = types.ModuleType("lightning.pytorch.strategies")
        strat_mod.Strategy = _FakeStrategy
        strat_mod.SingleDeviceStrategy = _FakeSingleDeviceStrategy
        strat_mod.StrategyRegistry = strat_reg

        trainer_mod = types.ModuleType("lightning.pytorch.trainer")
        conn_mod = types.ModuleType("lightning.pytorch.trainer.connectors")
        ac_mod = types.ModuleType("lightning.pytorch.trainer.connectors.accelerator_connector")

        class _FakeAcceleratorConnector:
            def _check_config_and_set_final_flags(self, strategy, accelerator, precision, plugins, sync_batchnorm):
                self._strategy_flag = strategy
                self._accelerator_flag = accelerator
                self._precision_flag = precision

            def _choose_auto_accelerator(self):
                return "cpu"

            def _choose_gpu_accelerator_backend(self):
                return "cuda"

            def _check_device_config_and_set_final_flags(self, devices, num_nodes):
                self._devices_flag = devices

            def _set_parallel_devices_and_init_accelerator(self):
                self._parallel_devices = ["cpu"]

            def _choose_strategy(self):
                return "single_device"

            def _check_strategy_and_fallback(self):
                pass

        ac_mod._AcceleratorConnector = _FakeAcceleratorConnector
        conn_mod.accelerator_connector = ac_mod

        for name, mod in {
            "lightning": l_mod,
            "lightning.pytorch": pl_mod,
            "lightning.pytorch.callbacks": cb_mod,
            "lightning.pytorch.loggers": log_mod,
            "lightning.pytorch.utilities": util_mod,
            "lightning.pytorch.utilities.rank_zero": rz_mod,
            "lightning.fabric": fab_mod,
            "lightning.fabric.loggers": fab_log_mod,
            "lightning.fabric.loggers.tensorboard": fab_tb_mod,
            "lightning.fabric.utilities": fab_util_mod,
            "lightning.fabric.utilities.device_parser": fab_dp_mod,
            "lightning.pytorch.accelerators": acc_mod,
            "lightning.pytorch.accelerators.cuda": acc_cuda_mod,
            "lightning.pytorch.accelerators.mps": acc_mps_mod,
            "lightning.pytorch.strategies": strat_mod,
            "lightning.pytorch.trainer": trainer_mod,
            "lightning.pytorch.trainer.connectors": conn_mod,
            "lightning.pytorch.trainer.connectors.accelerator_connector": ac_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

    return state


@pytest.fixture
def ml_env(monkeypatch: pytest.MonkeyPatch):
    """Ensure production modules that import torch/lightning can be imported cleanly."""
    state = _install_ml_stubs_if_missing(monkeypatch)
    # Clear cached imports of modules under test if we had to stub ML deps so each
    # test starts with clean module bindings.
    if state["stubbed"]:
        for mod_name in (
            "utils",
            "utils.hybrid_engine",
            "utils.training_utils",
            "basics.base_task",
            "scripts.train",
        ):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return state


# ---------------------------------------------------------------------------
# 1. PyTorch 2.6+ safe_torch_load + static audit of all call sites
# ---------------------------------------------------------------------------


def test_safe_torch_load_pytorch26_signature(ml_env, monkeypatch):
    import utils

    calls: List[Dict[str, Any]] = []
    expected_ckpt = {"state_dict": {"w": [1, 2, 3]}, "meta_path": pathlib.Path("foo/bar.ckpt")}

    def fake_torch_load_pt26(path, map_location=None, weights_only=True):
        calls.append({"path": path, "map_location": map_location, "weights_only": weights_only})
        if weights_only:
            raise RuntimeError("WeightsUnpickler error: Unsupported global pathlib.PosixPath")
        return expected_ckpt

    monkeypatch.setattr(utils.torch, "load", fake_torch_load_pt26)

    result = utils.safe_torch_load("checkpoints/demo.ckpt", map_location="cpu")

    assert result is expected_ckpt
    assert len(calls) == 1
    assert calls[0] == {
        "path": "checkpoints/demo.ckpt",
        "map_location": "cpu",
        "weights_only": False,
    }


def test_safe_torch_load_legacy_signature_fallback(ml_env, monkeypatch):
    import utils

    calls: List[Dict[str, Any]] = []
    expected_ckpt = {"state_dict": {"legacy": True}}

    def fake_torch_load_legacy(path, map_location=None):
        calls.append({"path": path, "map_location": map_location})
        return expected_ckpt

    monkeypatch.setattr(utils.torch, "load", fake_torch_load_legacy)

    result = utils.safe_torch_load("legacy.ckpt", map_location="cuda:0")

    assert result is expected_ckpt
    assert len(calls) == 1
    assert calls[0] == {"path": "legacy.ckpt", "map_location": "cuda:0"}


def test_zero_bare_torch_load_in_owned_files():
    """Every owned checkpoint/model loader must use safe_torch_load, never bare torch.load."""
    for rel_path in SAFE_TORCH_LOAD_CALLERS:
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)

        torch_load_calls: List[tuple[int, str | None]] = []
        safe_load_calls: List[int] = []

        class _Visitor(ast.NodeVisitor):
            def __init__(self):
                self.func_stack: List[str] = []

            def visit_FunctionDef(self, node: ast.FunctionDef):
                self.func_stack.append(node.name)
                self.generic_visit(node)
                self.func_stack.pop()

            def visit_Call(self, node: ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    torch_load_calls.append((node.lineno, self.func_stack[-1] if self.func_stack else None))
                if (
                    (isinstance(node.func, ast.Name) and node.func.id == "safe_torch_load")
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "safe_torch_load")
                ):
                    safe_load_calls.append(node.lineno)
                self.generic_visit(node)

        _Visitor().visit(tree)

        if rel_path == "utils/__init__.py":
            assert len(torch_load_calls) == 2
            assert all(fn == "safe_torch_load" for _, fn in torch_load_calls)
            assert len(safe_load_calls) >= 1
        else:
            assert torch_load_calls == [], f"Bare torch.load found in {rel_path}: {torch_load_calls}"
            assert len(safe_load_calls) >= 1, f"Expected safe_torch_load call in {rel_path}"


# ---------------------------------------------------------------------------
# 2. scripts/train.py: _is_cuda_oom & main-process startup guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_msg",
    [
        "CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 14.76 GiB total capacity)",
        "HIP out of memory. Tried to allocate 512.00 MiB",
        "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)",
        "cudaErrorMemoryAllocation: out of memory",
        "Not enough memory to allocate tensor",
    ],
)
def test_is_cuda_oom_accepts_genuine_oom_errors(ml_env, exc_msg):
    import scripts.train as train_mod

    assert train_mod._is_cuda_oom(RuntimeError(exc_msg)) is True


def test_is_cuda_oom_accepts_cuda_oom_exception_class(ml_env):
    import scripts.train as train_mod
    import torch

    oom_cls = getattr(torch.cuda, "OutOfMemoryError")
    assert train_mod._is_cuda_oom(oom_cls("allocated")) is True


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("CUDA error: device-side assert triggered"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("CUDA error: misaligned address"),
        RuntimeError("CUDA error: no kernel image is available for execution on the device"),
        RuntimeError("CUDA error: invalid device function"),
        RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED when calling cublasSgemm"),
        RuntimeError("CUBLAS_STATUS_INVALID_VALUE"),
        RuntimeError("CUBLAS_STATUS_NOT_INITIALIZED"),
        KeyError("audio_sample_rate"),
        ValueError("invalid tensor shape"),
    ],
)
def test_is_cuda_oom_rejects_non_oom_cuda_and_runtime_errors(ml_env, exc):
    import scripts.train as train_mod

    assert train_mod._is_cuda_oom(exc) is False


def test_train_initialize_runtime_skips_in_worker_process(ml_env, monkeypatch, capsys):
    import scripts.train as train_mod

    called = {"set_hparams": 0, "hybrid": 0}
    monkeypatch.setattr(train_mod, "_is_main_process", lambda: False)
    monkeypatch.setattr(train_mod, "set_hparams", lambda *a, **kw: called.__setitem__("set_hparams", called["set_hparams"] + 1))
    monkeypatch.setattr(train_mod, "configure_hybrid_runtime", lambda *a, **kw: called.__setitem__("hybrid", called["hybrid"] + 1))

    result = train_mod.initialize_training_runtime(call_set_hparams=True)

    assert result is False
    assert called == {"set_hparams": 0, "hybrid": 0}
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_train_initialize_runtime_runs_in_main_process_and_emits_bilingual_logs(ml_env, monkeypatch, capsys):
    import scripts.train as train_mod

    hybrid_calls = []
    monkeypatch.setattr(train_mod, "_is_main_process", lambda: True)
    monkeypatch.setattr(train_mod, "configure_hybrid_runtime", lambda hp: hybrid_calls.append(dict(hp)))
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)

    train_mod.hparams.clear()
    train_mod.hparams.update({"max_batch_frames": 40000, "nccl_p2p": False})

    result = train_mod.initialize_training_runtime(call_set_hparams=False)

    assert result is True
    assert train_mod.hparams["max_val_batch_frames"] == 40000
    assert len(hybrid_calls) == 1
    assert train_mod.os.environ.get("NCCL_P2P_DISABLE") == "1"
    out = capsys.readouterr().out
    assert "[DS-TRN-001]" in out
    assert "[DS-TRN-002]" in out
    assert "[TH]" in out and "[EN]" in out


# ---------------------------------------------------------------------------
# 3. utils/hybrid_engine.py: ds_workers=0, None guards, T4 tier, CPU fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_cuda", [True, False])
def test_hybrid_engine_preserves_explicit_ds_workers_zero(ml_env, monkeypatch, has_cuda):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": has_cuda,
            "gpu_count": 1 if has_cuda else 0,
            "gpu_name": "Tesla T4" if has_cuda else "CPU Only",
            "vram_gb": 15.0 if has_cuda else 0.0,
            "bf16_supported": False,
            "cpu_cores": 8,
            "ram_gb": 16.0,
        },
    )

    hp = {
        "hybrid_cpu_gpu": True,
        "hybrid_auto_tune": True,
        "ds_workers": 0,
        "max_batch_frames": 40000,
        "accumulate_grad_batches": 1,
    }
    he.configure_hybrid_runtime(hp, log_fn=lambda th, en: None)

    assert hp["ds_workers"] == 0


@pytest.mark.parametrize("raw_workers", ["auto", None])
def test_hybrid_engine_auto_sets_workers_when_auto_or_none(ml_env, monkeypatch, raw_workers):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": True,
            "gpu_count": 1,
            "gpu_name": "Tesla T4",
            "vram_gb": 15.0,
            "bf16_supported": False,
            "cpu_cores": 8,
            "ram_gb": 16.0,
        },
    )

    hp = {
        "hybrid_cpu_gpu": True,
        "hybrid_auto_tune": True,
        "ds_workers": raw_workers,
        "dataloader_prefetch_factor": None,
        "max_batch_frames": None,
        "accumulate_grad_batches": None,
    }
    he.configure_hybrid_runtime(hp, log_fn=lambda th, en: None)

    assert hp["ds_workers"] == 4
    assert hp["dataloader_prefetch_factor"] == 4


def test_hybrid_engine_clamps_ds_workers_exceeding_cpu_cores(ml_env, monkeypatch):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": False,
            "gpu_count": 0,
            "gpu_name": "CPU Only",
            "vram_gb": 0.0,
            "bf16_supported": False,
            "cpu_cores": 2,
            "ram_gb": 8.0,
        },
    )

    hp = {"hybrid_cpu_gpu": True, "hybrid_auto_tune": True, "ds_workers": 16}
    he.configure_hybrid_runtime(hp, log_fn=lambda th, en: None)

    assert 0 <= hp["ds_workers"] <= 2


def test_hybrid_engine_t4_vram_tier_caps_frames_and_preserves_effective_batch(ml_env, monkeypatch):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": True,
            "gpu_count": 1,
            "gpu_name": "Tesla T4",
            "vram_gb": 15.0,
            "bf16_supported": False,
            "cpu_cores": 2,
            "ram_gb": 12.7,
        },
    )

    hp = {
        "hybrid_cpu_gpu": True,
        "hybrid_auto_tune": True,
        "ds_workers": 0,
        "max_batch_frames": 80000,
        "accumulate_grad_batches": 1,
    }
    he.configure_hybrid_runtime(hp, log_fn=lambda th, en: None)

    assert hp["max_batch_frames"] == 40000
    assert hp["max_batch_frames"] <= 50000
    assert hp["accumulate_grad_batches"] == 2
    assert hp["max_batch_frames"] * hp["accumulate_grad_batches"] == 80000


def test_hybrid_engine_t4_tier_leaves_safe_batch_frames_unchanged(ml_env, monkeypatch):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": True,
            "gpu_count": 1,
            "gpu_name": "Tesla T4",
            "vram_gb": 15.0,
            "bf16_supported": False,
            "cpu_cores": 2,
            "ram_gb": 12.7,
        },
    )

    hp = {
        "hybrid_cpu_gpu": True,
        "hybrid_auto_tune": True,
        "ds_workers": 0,
        "max_batch_frames": 45000,
        "accumulate_grad_batches": 1,
    }
    he.configure_hybrid_runtime(hp, log_fn=lambda th, en: None)

    assert hp["max_batch_frames"] == 45000
    assert hp["accumulate_grad_batches"] == 1


@pytest.mark.parametrize("precision", ["16-true", "bf16-true", "16", "bf16", "16-mixed", "bf16-mixed"])
@pytest.mark.parametrize("accelerator", ["gpu", "cuda"])
def test_hybrid_engine_cpu_fallback_converts_precision_and_accelerator(
    ml_env, monkeypatch, capsys, precision, accelerator
):
    import utils.hybrid_engine as he

    monkeypatch.setattr(
        he,
        "detect_compute_topology",
        lambda: {
            "has_cuda": False,
            "gpu_count": 0,
            "gpu_name": "CPU Only",
            "vram_gb": 0.0,
            "bf16_supported": False,
            "cpu_cores": 4,
            "ram_gb": 16.0,
        },
    )

    hp = {
        "hybrid_cpu_gpu": True,
        "hybrid_auto_tune": True,
        "ds_workers": 0,
        "pl_trainer_precision": precision,
        "pl_trainer_accelerator": accelerator,
    }
    he.configure_hybrid_runtime(hp)

    assert hp["pl_trainer_precision"] == "32-true"
    assert hp["pl_trainer_accelerator"] == "cpu"
    assert hp["ds_workers"] == 0
    out = capsys.readouterr().out
    assert "[DS-HYB-001]" in out
    assert "[DS-HYB-002]" in out
    assert "[DS-HYB-003]" in out
    assert "[TH]" in out and "[EN]" in out


# ---------------------------------------------------------------------------
# 4. utils/training_utils.py: strategy normalization, mutable default, logger
# ---------------------------------------------------------------------------


def test_training_utils_strategy_normalization_and_no_mutable_default(ml_env):
    import utils.training_utils as tu

    sig = inspect.signature(tu.get_strategy)
    assert sig.parameters["strategy"].default is None

    assert tu.normalize_strategy_config(None) == {"name": "auto"}
    assert tu.normalize_strategy_config("auto") == {"name": "auto"}
    assert tu.normalize_strategy_config("ddp") == {"name": "ddp"}
    assert tu.normalize_strategy_config("") == {"name": "auto"}
    assert tu.normalize_strategy_config({}) == {"name": "auto"}

    caller_dict = {"name": "ddp", "find_unused_parameters": True}
    normalized = tu.normalize_strategy_config(caller_dict)
    assert normalized == {"name": "ddp", "find_unused_parameters": True}
    assert normalized is not caller_dict

    # Driving get_strategy directly with a string must not crash with TypeError
    strat_from_str = tu.get_strategy(devices=1, num_nodes=1, accelerator="cpu", strategy="auto")
    strat_from_dict = tu.get_strategy(devices=1, num_nodes=1, accelerator="cpu", strategy={"name": "auto"})
    assert type(strat_from_str) is type(strat_from_dict)


def test_tensorboard_logger_finalize_uses_private_all_rank_experiment(ml_env, monkeypatch):
    import utils.training_utils as tu

    events: List[str] = []

    class _FakeWriter:
        def flush(self):
            events.append("flush")

        def close(self):
            events.append("close")

    monkeypatch.setattr(tu.rank_zero_only, "rank", 1)
    logger = tu.DsTensorBoardLogger.__new__(tu.DsTensorBoardLogger)
    logger._all_rank_experiment = _FakeWriter()

    logger.finalize("success")

    assert events == ["flush", "close"]


# ---------------------------------------------------------------------------
# 5. basics/base_task.py: binary validation (DS-TRN-003), SameFileError, val_dataloader, lr_schedulers
# ---------------------------------------------------------------------------


def test_validate_binary_data_dir_raises_bilingual_ds_trn_003_on_missing(ml_env, tmp_path):
    from basics.base_task import validate_binary_data_dir

    # Case 1: directory itself missing
    with pytest.raises(FileNotFoundError) as exc_dir:
        validate_binary_data_dir(tmp_path / "nonexistent", {"th": "dictionaries/thai_dict.txt"})
    msg_dir = str(exc_dir.value)
    assert "DS-TRN-003" in msg_dir
    assert "[TH]" in msg_dir and "[EN]" in msg_dir

    # Case 2: partial directory (missing train.data and dictionary-th.txt)
    binary_dir = tmp_path / "binary"
    binary_dir.mkdir()
    (binary_dir / "spk_map.json").write_text("{}", encoding="utf-8")
    (binary_dir / "lang_map.json").write_text("{}", encoding="utf-8")
    (binary_dir / "valid.data").write_bytes(b"ok")

    with pytest.raises(FileNotFoundError) as exc_partial:
        validate_binary_data_dir(binary_dir, {"th": "dictionaries/thai_dict.txt"})
    msg_partial = str(exc_partial.value)
    assert "DS-TRN-003" in msg_partial
    assert "train.data" in msg_partial
    assert "dictionary-th.txt" in msg_partial

    # Case 3: all required files exist -> passes
    (binary_dir / "train.data").write_bytes(b"ok")
    (binary_dir / "dictionary-th.txt").write_text("a\ta\n", encoding="utf-8")
    validate_binary_data_dir(binary_dir, {"th": "dictionaries/thai_dict.txt"})


def test_safe_copy_file_handles_same_file_error(ml_env, tmp_path):
    from basics.base_task import _safe_copy_file

    src = tmp_path / "spk_map.json"
    dst = tmp_path / "copied_spk_map.json"
    src.write_text('{"s0": 0}', encoding="utf-8")

    assert _safe_copy_file(src, dst) is True
    assert dst.read_text(encoding="utf-8") == '{"s0": 0}'

    # Copying a file onto itself must not raise shutil.SameFileError
    assert _safe_copy_file(src, src) is False
    assert src.read_text(encoding="utf-8") == '{"s0": 0}'


def test_base_task_val_dataloader_uses_zero_workers_and_lr_scheduler_none_safe(ml_env):
    import basics.base_task as bt

    # Use a plain SimpleNamespace as `self` so read-only LightningModule properties
    # (`global_rank`, `global_step`, `logger`) work identically under real & mocked Lightning.
    task = types.SimpleNamespace(
        valid_dataset=types.SimpleNamespace(
            collater=lambda x: x,
            sizes=[10],
            num_frames=lambda idx: 10,
            __len__=lambda self=None: 1,
        ),
        max_val_batch_frames=1000,
        max_val_batch_size=4,
        num_replicas=1,
        global_rank=0,
    )

    dl = bt.BaseTask.val_dataloader(task)
    assert dl.num_workers == 0
    assert getattr(dl, "persistent_workers", False) is False

    # Verify training_step tolerates self.lr_schedulers() returning None
    logged_bar: List[Dict[str, Any]] = []
    logged_tb: List[Dict[str, Any]] = []
    bt.hparams["log_interval"] = 1
    task.global_step = 1
    task._training_step = lambda sample: (0.5, {"loss": 0.5, "batch_size": 1.0})
    task.log_dict = lambda d, **kw: logged_bar.append(dict(d))
    task.log = lambda k, v, **kw: logged_bar.append({k: v})
    task.lr_schedulers = lambda: None
    task.logger = types.SimpleNamespace(log_metrics=lambda d, step: logged_tb.append(dict(d)))

    loss = bt.BaseTask.training_step(task, {"size": 1}, 0)
    assert loss == 0.5
    assert len(logged_tb) == 1
    assert "training/lr" not in logged_tb[0]


# ---------------------------------------------------------------------------
# 6. Worker-safe datasets & CUDA guard in variance_task.py / acoustic_task.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path,cls_name",
    [
        ("training/variance_task.py", "VarianceDataset"),
        ("training/acoustic_task.py", "AcousticDataset"),
    ],
)
def test_dataset_collater_never_reads_global_hparams(rel_path, cls_name):
    """Dataset.collater runs inside DataLoader workers and must NEVER access global hparams."""
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    target_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls_name
    )
    collater_fn = next(
        node for node in target_cls.body if isinstance(node, ast.FunctionDef) and node.name == "collater"
    )
    hparams_refs = [
        node.lineno
        for node in ast.walk(collater_fn)
        if isinstance(node, ast.Name) and node.id == "hparams"
    ]
    assert hparams_refs == [], f"{cls_name}.collater references global hparams at lines {hparams_refs}"

    # Verify __init__ uses hparams.get('dataset_size_key', 'lengths')
    init_fn = next(
        node for node in target_cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    init_src = ast.get_source_segment(source, init_fn)
    assert "hparams.get('dataset_size_key', 'lengths')" in init_src


def test_variance_task_fused_kernels_guarded_by_cuda_available():
    source = (REPO_ROOT / "training/variance_task.py").read_text(encoding="utf-8")
    assert "hparams.get('use_fused_kernels', False) and torch.cuda.is_available()" in source


# ---------------------------------------------------------------------------
# 7. Static & Ruff invariants: AutoDsDict, diffusion solvers, scripts/vocode.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_path", ["AutoDsDict.py", "dt_modules/autodsdict.py"])
def test_autodsdict_has_no_duplicate_keys(rel_path):
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    dict_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXACT_PHONEME_TYPES":
                    dict_node = node.value
                    break
    assert isinstance(dict_node, ast.Dict), f"EXACT_PHONEME_TYPES dict not found in {rel_path}"

    literal_keys = [k.value for k in dict_node.keys if isinstance(k, ast.Constant)]
    assert len(literal_keys) == len(set(literal_keys)), f"Duplicate keys in {rel_path}"
    assert literal_keys.count("uh") == 1


@pytest.mark.parametrize("rel_path", ["inference/dpm_solver_pytorch.py", "inference/uni_pc.py"])
def test_diffusion_model_wrapper_has_no_mutable_defaults(rel_path):
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "model_wrapper"
    )
    for default in fn.args.defaults:
        assert not isinstance(default, (ast.Dict, ast.List, ast.Set)), (
            f"Mutable default found in {rel_path}:model_wrapper"
        )


def test_scripts_vocode_imports_tqdm_and_ruff_clean():
    vocode_src = (REPO_ROOT / "scripts/vocode.py").read_text(encoding="utf-8")
    tree = ast.parse(vocode_src, filename="scripts/vocode.py")
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.asname or alias.name)
    assert "tqdm" in imported_names

    ruff_bin = shutil.which("ruff")
    if ruff_bin is not None:
        proc = subprocess.run(
            [
                ruff_bin,
                "check",
                "--select",
                "E9,F63,F7,F82,F601,B006",
                *M2_OWNED_FILES,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Ruff check failed:\n{proc.stdout}\n{proc.stderr}"


def test_utils_package_imports_cleanly_without_ml_deps():
    """Importing utils.hparams / utils.multiprocess_utils / utils.bilingual_logger must not fail without torch/numpy."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, '.'); "
                "import utils; "
                "from utils import hparams as hp_from_pkg; "
                "from utils.hparams import hparams as hp_from_mod; "
                "import utils.multiprocess_utils; import utils.bilingual_logger; "
                "assert hasattr(utils, 'safe_torch_load'); "
                "assert hp_from_pkg is hp_from_mod and isinstance(hp_from_mod, dict)"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"utils import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
