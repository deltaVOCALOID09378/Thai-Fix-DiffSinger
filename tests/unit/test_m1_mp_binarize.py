# -*- coding: utf-8 -*-
"""
Unit tests for M1: Multiprocessing, Binarization, Hparams & Bilingual Diagnostics.

Follows port-test-quality discipline:
- Exercises real `spawn` child processes (no mocking of chunked_multiprocess_run).
- Asserts exact counts, ordering, PIDs, error codes, and bilingual [TH]/[EN] structure.
- Runs cleanly in lightweight Python 3.13 environments (pytest + pyyaml only, no torch required).
"""

import ast
import importlib
import os
import pickle
import sys
import types
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.bilingual_logger import format_bilingual_error  # noqa: E402
from utils.hparams import (  # noqa: E402
    REPO_ROOT as HPARAMS_REPO_ROOT,
    hparams,
    load_config_chain,
    override_config,
    parse_hparam_value,
    resolve_repo_path,
    set_hparams,
    write_yaml_atomic,
)
from utils.multiprocess_utils import (  # noqa: E402
    chunked_multiprocess_run,
    chunked_worker_run,
)


# ---------------------------------------------------------------------------
# Top-level picklable worker functions for real `spawn` multiprocessing tests
# ---------------------------------------------------------------------------


def _worker_read_hparams(item_idx: int):
    """Read global hparams via module-level import binding inside a spawned child."""
    from utils.hparams import hparams as bound_hparams

    return {
        "idx": item_idx,
        "pid": os.getpid(),
        "audio_sample_rate": bound_hparams["audio_sample_rate"],
        "hop_size": bound_hparams["hop_size"],
        "num_workers": bound_hparams["binarization_args"]["num_workers"],
        "has_stale_key": "stale_only_key" in bound_hparams,
    }


def _worker_raise_on_bad_item(item_idx: int):
    if item_idx == 1:
        raise ValueError("corrupted wav header")
    return item_idx * 10


def _worker_hard_crash(item_idx: int):
    if item_idx == 1:
        os._exit(42)
    return item_idx


# ---------------------------------------------------------------------------
# 1. Real `spawn` Multiprocessing Tests (BM-01, BM-03, BM-10)
# ---------------------------------------------------------------------------


class TestMultiprocessHparamsHydration:
    def teardown_method(self):
        hparams.clear()

    def test_spawn_worker_hydrates_hparams_in_place_and_preserves_order(self):
        parent_pid = os.getpid()
        hparams.clear()
        hparams.update(
            {
                "audio_sample_rate": 44100,
                "hop_size": 512,
                "binarization_args": {"num_workers": 2},
                "stale_only_key": True,
            }
        )

        jobs = [(i,) for i in range(6)]
        results = list(
            chunked_multiprocess_run(
                _worker_read_hparams,
                jobs,
                num_workers=2,
                ordered=True,
                start_method="spawn",
            )
        )

        assert len(results) == 6
        assert [r["idx"] for r in results] == [0, 1, 2, 3, 4, 5]
        for r in results:
            assert r["pid"] != parent_pid, "Expected real spawned child process, not main process"
            assert r["audio_sample_rate"] == 44100
            assert r["hop_size"] == 512
            assert r["num_workers"] == 2
            assert r["has_stale_key"] is True

    def test_spawn_worker_refreshes_hparams_across_repeated_runs(self):
        hparams.clear()
        hparams.update(
            {
                "audio_sample_rate": 44100,
                "hop_size": 512,
                "binarization_args": {"num_workers": 2},
                "stale_only_key": True,
            }
        )
        first = list(
            chunked_multiprocess_run(
                _worker_read_hparams, [(0,), (1,)], num_workers=2, start_method="spawn"
            )
        )
        assert [r["audio_sample_rate"] for r in first] == [44100, 44100]
        assert all(r["has_stale_key"] is True for r in first)

        # Mutate in-place and remove stale key; next spawn run must see clean snapshot.
        hparams.clear()
        hparams.update(
            {
                "audio_sample_rate": 48000,
                "hop_size": 256,
                "binarization_args": {"num_workers": 1},
            }
        )
        second = list(
            chunked_multiprocess_run(
                _worker_read_hparams, [(0,), (1,)], num_workers=2, start_method="spawn"
            )
        )
        assert len(second) == 2
        assert [r["audio_sample_rate"] for r in second] == [48000, 48000]
        assert [r["hop_size"] for r in second] == [256, 256]
        assert all(r["has_stale_key"] is False for r in second)

    def test_spawn_unordered_mode_returns_exact_result_set(self):
        hparams.clear()
        hparams.update(
            {
                "audio_sample_rate": 22050,
                "hop_size": 256,
                "binarization_args": {"num_workers": 2},
            }
        )
        jobs = [(i,) for i in range(5)]
        results = list(
            chunked_multiprocess_run(
                _worker_read_hparams,
                jobs,
                num_workers=2,
                ordered=False,
                start_method="spawn",
            )
        )
        assert len(results) == 5
        assert sorted(r["idx"] for r in results) == [0, 1, 2, 3, 4]
        assert all(r["audio_sample_rate"] == 22050 for r in results)

    def test_empty_args_yields_nothing_immediately(self):
        results = list(
            chunked_multiprocess_run(
                _worker_read_hparams, [], num_workers=2, start_method="spawn"
            )
        )
        assert results == []

    def test_chunked_worker_run_mutates_hparams_in_place_preserving_dict_identity(self):
        original_dict = hparams
        original_id = id(hparams)
        hparams.clear()
        hparams["old_key"] = 1

        collected = []

        class _LocalQueue:
            def put(self, val):
                collected.append(val)

        chunked_worker_run(
            lambda x: (x, hparams["audio_sample_rate"]),
            [(7,)],
            results_queue=_LocalQueue(),
            init_hparams={"audio_sample_rate": 32000},
        )

        hparams_module = sys.modules["utils.hparams"]
        assert id(hparams_module.hparams) == original_id
        assert hparams_module.hparams is original_dict
        assert hparams_module.hparams == {"audio_sample_rate": 32000}
        assert "old_key" not in hparams_module.hparams
        assert collected == [(7, 32000)]

    def test_worker_item_exception_yields_none_and_logs_bilingual_ds_mp_002(self, capsys):
        collected = []

        class _LocalQueue:
            def put(self, val):
                collected.append(val)

        chunked_worker_run(
            _worker_raise_on_bad_item,
            [(0,), (1,), (2,)],
            results_queue=_LocalQueue(),
        )
        captured = capsys.readouterr()

        assert collected == [0, None, 20]
        assert "DS-MP-002" in captured.err
        assert "[TH]" in captured.err
        assert "[EN]" in captured.err
        assert "corrupted wav header" in captured.err

    def test_worker_premature_exit_raises_bilingual_runtime_error_without_deadlock(self):
        with pytest.raises(RuntimeError) as exc_info:
            list(
                chunked_multiprocess_run(
                    _worker_hard_crash,
                    [(0,), (1,), (2,), (3,)],
                    num_workers=2,
                    ordered=True,
                    start_method="spawn",
                )
            )
        msg = str(exc_info.value)
        assert "DS-MP-001" in msg
        assert "[TH]" in msg
        assert "[EN]" in msg
        assert "exitcode=42" in msg


# ---------------------------------------------------------------------------
# 2. Hparams Parser, Config Chain, Override & Atomic Write Tests (BM-07)
# ---------------------------------------------------------------------------


class TestHparamsCore:
    def teardown_method(self):
        hparams.clear()

    def test_parse_hparam_value_handles_all_safe_types_without_eval(self):
        # Case-insensitive booleans & nulls
        assert parse_hparam_value("false") is False
        assert parse_hparam_value("FALSE") is False
        assert parse_hparam_value("true") is True
        assert parse_hparam_value("True") is True
        assert parse_hparam_value("null") is None
        assert parse_hparam_value("None") is None
        assert parse_hparam_value("NULL") is None

        # Numbers & containers
        assert parse_hparam_value("44100", existing_value=48000) == 44100
        assert parse_hparam_value("1e-4", existing_value=0.001) == pytest.approx(1e-4)
        assert parse_hparam_value("2", existing_value=0.5) == 2.0
        assert isinstance(parse_hparam_value("2", existing_value=0.5), float)
        assert parse_hparam_value("[1, 2, 3]") == [1, 2, 3]
        assert parse_hparam_value("{'name': 'auto'}") == {"name": "auto"}

        # Safe None-default handling (no TypeError: NoneType takes no arguments)
        assert parse_hparam_value("custom_value", existing_value=None) == "custom_value"
        assert parse_hparam_value("0", existing_value=None) == 0
        assert parse_hparam_value("false", existing_value=None) is False

        # Bare strings & paths with spaces
        assert parse_hparam_value("data/my voice/wavs") == "data/my voice/wavs"

        # Code execution payload MUST NOT execute; returns literal string safely
        payload = "__import__('os').system('echo SHOULD_NOT_RUN')"
        assert parse_hparam_value(payload) == payload

        # Invalid boolean string when existing value is bool
        with pytest.raises(ValueError) as exc_info:
            parse_hparam_value("maybe", existing_value=True)
        assert "DS-CFG-004" in str(exc_info.value)
        assert "[TH]" in str(exc_info.value)
        assert "[EN]" in str(exc_info.value)

    def test_override_config_guards_scalar_and_none_to_dict(self):
        base = {
            "pl_trainer_strategy": "auto",
            "extra": None,
            "nested": {"a": 1, "b": 2},
        }
        patch = {
            "pl_trainer_strategy": {"name": "ddp", "find_unused_parameters": False},
            "extra": {"enabled": True},
            "nested": {"b": 99, "c": 3},
        }
        override_config(base, patch)
        assert base == {
            "pl_trainer_strategy": {"name": "ddp", "find_unused_parameters": False},
            "extra": {"enabled": True},
            "nested": {"a": 1, "b": 99, "c": 3},
        }
        # Verify deepcopy prevents aliasing patch dict
        patch["extra"]["enabled"] = False
        assert base["extra"]["enabled"] is True

    def test_load_config_chain_off_root_empty_yaml_and_no_global_mutation(self, tmp_path, monkeypatch):
        cfg_dir = tmp_path / "custom_configs"
        cfg_dir.mkdir()
        (cfg_dir / "base.yaml").write_text(
            "audio_sample_rate: 44100\n"
            "pl_trainer_strategy: auto\n"
            "binarization_args:\n"
            "  num_workers: 4\n"
            "  shuffle: true\n",
            encoding="utf-8",
        )
        (cfg_dir / "empty.yaml").write_text("", encoding="utf-8")
        child = cfg_dir / "child.yaml"
        child.write_text(
            "base_config:\n"
            "  - ./base.yaml\n"
            "  - ./empty.yaml\n"
            "pl_trainer_strategy:\n"
            "  name: auto\n"
            "binarization_args:\n"
            "  num_workers: 0\n",
            encoding="utf-8",
        )

        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)

        hparams.clear()
        hparams["sentinel"] = "untouched"

        loaded = load_config_chain(child)
        assert loaded["audio_sample_rate"] == 44100
        assert loaded["pl_trainer_strategy"] == {"name": "auto"}
        assert loaded["binarization_args"] == {"num_workers": 0, "shuffle": True}
        assert hparams == {"sentinel": "untouched"}

        # Off-root repo path resolution
        resolved_base = resolve_repo_path("configs/base.yaml")
        assert resolved_base == (HPARAMS_REPO_ROOT / "configs/base.yaml").resolve()
        assert resolved_base.exists()

    def test_load_config_chain_bilingual_errors_for_missing_and_invalid_yaml(self, tmp_path):
        with pytest.raises(FileNotFoundError) as exc_missing:
            load_config_chain(tmp_path / "does_not_exist.yaml")
        assert "DS-CFG-001" in str(exc_missing.value)
        assert "[TH]" in str(exc_missing.value)
        assert "[EN]" in str(exc_missing.value)

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("key: [unclosed\n", encoding="utf-8")
        with pytest.raises(ValueError) as exc_syntax:
            load_config_chain(bad_yaml)
        assert "DS-CFG-002" in str(exc_syntax.value)
        assert "[TH]" in str(exc_syntax.value)
        assert "[EN]" in str(exc_syntax.value)

        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError) as exc_root:
            load_config_chain(list_yaml)
        assert "DS-CFG-003" in str(exc_root.value)
        assert "[TH]" in str(exc_root.value)
        assert "[EN]" in str(exc_root.value)

    def test_set_hparams_dotted_nested_keys_split_once_and_atomic_dump(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cfg = tmp_path / "exp_cfg.yaml"
        cfg.write_text(
            "audio_sample_rate: 44100\n"
            "hybrid_cpu_gpu: true\n"
            "nullable_key: null\n"
            "binarization_args:\n"
            "  num_workers: 4\n"
            "  shuffle: true\n",
            encoding="utf-8",
        )

        result = set_hparams(
            config=str(cfg),
            exp_name="unit_test_exp",
            hparams_str=(
                "hybrid_cpu_gpu=false,"
                "binarization_args.num_workers=0,"
                "nullable_key=override_str,"
                "custom_eq=a=b=c,"
                "custom_list=[1, 2]"
            ),
            print_hparams=False,
            global_hparams=True,
        )

        assert result["hybrid_cpu_gpu"] is False
        assert result["binarization_args"]["num_workers"] == 0
        assert result["binarization_args"]["shuffle"] is True
        assert result["nullable_key"] == "override_str"
        assert result["custom_eq"] == "a=b=c"
        assert result["custom_list"] == [1, 2]

        ckpt_cfg = tmp_path / "checkpoints" / "unit_test_exp" / "config.yaml"
        assert ckpt_cfg.exists()
        # No leftover atomic temp files
        leftovers = list(ckpt_cfg.parent.glob("*.tmp"))
        assert leftovers == []
        dumped = yaml.safe_load(ckpt_cfg.read_text(encoding="utf-8"))
        assert dumped["base_config"] == []
        assert dumped["binarization_args"]["num_workers"] == 0
        assert dumped["hybrid_cpu_gpu"] is False

    def test_write_yaml_atomic_utf8_roundtrip_and_no_tmp_leftover(self, tmp_path):
        target = tmp_path / "sub" / "thai_config.yaml"
        payload = {"title": "ทดสอบภาษาไทย", "nested": {"num_workers": 0, "enabled": False}}
        written = write_yaml_atomic(target, payload)
        assert written == target
        assert yaml.safe_load(target.read_text(encoding="utf-8")) == payload
        assert list(target.parent.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# 3. BaseBinarizer Fail-Fast, Partial Warnings & Split Cache Cleanup (BM-02, BM-06, BM-10)
# ---------------------------------------------------------------------------


def _import_base_binarizer_with_lightweight_stubs():
    """Import basics.base_binarizer even when optional ML deps are absent, returning (module, cleanup_fn)."""
    saved_modules = {}
    injected_names = []

    def _inject(name: str, mod: types.ModuleType):
        if name not in sys.modules:
            sys.modules[name] = mod
            injected_names.append(name)

    # Check if optional ML libraries are installed; if not, install minimal faithful stubs.
    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        np_mod = types.ModuleType("numpy")

        class _FakeNdarray:
            def __init__(self, shape):
                self.shape = shape

        np_mod.ndarray = _FakeNdarray
        _inject("numpy", np_mod)

    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        torch_mod = types.ModuleType("torch")
        torch_mod.device = lambda d: str(d)
        cuda_ns = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )
        torch_mod.cuda = cuda_ns
        _inject("torch", torch_mod)

    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError:
        mpl_mod = types.ModuleType("matplotlib")
        plt_mod = types.ModuleType("matplotlib.pyplot")
        plt_mod.close = lambda fig=None: None
        mpl_mod.pyplot = plt_mod
        _inject("matplotlib", mpl_mod)
        _inject("matplotlib.pyplot", plt_mod)

    try:
        import tqdm  # noqa: F401
    except ModuleNotFoundError:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, **kwargs: it
        _inject("tqdm", tqdm_mod)

    # Stub heavy utils imported by basics.base_binarizer if h5py/torch aren't installed.
    try:
        import h5py  # noqa: F401
    except ModuleNotFoundError:
        idx_mod = types.ModuleType("utils.indexed_datasets")

        class _FakeBuilder:
            def __init__(self, path, prefix, allowed_attr=None):
                self.path = Path(path)
                self.prefix = prefix
                self.items = []
                self.finalized = False

            def add_item(self, item):
                idx = len(self.items)
                self.items.append(item)
                return idx

            def finalize(self):
                self.finalized = True

        idx_mod.IndexedDatasetBuilder = _FakeBuilder
        _inject("utils.indexed_datasets", idx_mod)

        plot_mod = types.ModuleType("utils.plot")
        plot_mod.distribution_to_figure = lambda **kwargs: types.SimpleNamespace(
            savefig=lambda **kw: None
        )
        _inject("utils.plot", plot_mod)

    if "basics.base_binarizer" in sys.modules:
        saved_modules["basics.base_binarizer"] = sys.modules["basics.base_binarizer"]
        del sys.modules["basics.base_binarizer"]

    mod = importlib.import_module("basics.base_binarizer")

    def _cleanup():
        if "basics.base_binarizer" in sys.modules:
            del sys.modules["basics.base_binarizer"]
        for k, v in saved_modules.items():
            sys.modules[k] = v
        for name in reversed(injected_names):
            sys.modules.pop(name, None)

    return mod, _cleanup


class TestBaseBinarizerFailFastAndCleanup:
    def teardown_method(self):
        hparams.clear()

    def test_zero_item_success_raises_bilingual_binarization_error(self, tmp_path):
        mod, cleanup = _import_base_binarizer_with_lightweight_stubs()
        try:
            class _AllFailBinarizer(mod.BaseBinarizer):
                def __init__(self, out_dir: Path):
                    self.binary_data_dir = out_dir
                    self.data_attrs = []
                    self.binarization_args = {"num_workers": 0}
                    self.augmentation_args = {}
                    self.spk_map = {"spk0": 0}
                    self.items = {
                        "0:a": {"wav_fn": "a.wav"},
                        "0:b": {"wav_fn": "b.wav"},
                        "0:c": {"wav_fn": "c.wav"},
                    }
                    self._train_item_names = ["0:a", "0:b", "0:c"]
                    self._valid_item_names = []

                def process_item(self, item_name, meta_data, binarization_args):
                    return None

            out_dir = tmp_path / "binary_fail"
            out_dir.mkdir()
            b = _AllFailBinarizer(out_dir)

            with pytest.raises(mod.BinarizationError) as exc_info:
                b.process_dataset("train", num_workers=0, apply_augmentation=False)

            msg = str(exc_info.value)
            assert "DS-BIN-001" in msg
            assert "[TH]" in msg
            assert "[EN]" in msg
            assert "[แก้ปัญหา / Fix-TH]" in msg
            assert "[Action   / Fix-EN]" in msg
            assert "3" in msg
            assert not (out_dir / "train.meta").exists()
        finally:
            cleanup()

    def test_partial_item_failure_succeeds_and_logs_bilingual_ds_bin_002(self, tmp_path, capsys):
        mod, cleanup = _import_base_binarizer_with_lightweight_stubs()
        try:
            class _PartialFailBinarizer(mod.BaseBinarizer):
                def __init__(self, out_dir: Path):
                    self.binary_data_dir = out_dir
                    self.data_attrs = []
                    self.binarization_args = {"num_workers": 0}
                    self.augmentation_args = {}
                    self.spk_map = {"spk0": 0}
                    self.items = {
                        "0:ok1": {},
                        "0:bad": {},
                        "0:ok2": {},
                    }
                    self._train_item_names = []
                    self._valid_item_names = ["0:ok1", "0:bad", "0:ok2"]

                def process_item(self, item_name, meta_data, binarization_args):
                    if item_name == "0:bad":
                        return None
                    return {
                        "name": item_name,
                        "ph_text": "a",
                        "spk_id": 0,
                        "spk_name": "spk0",
                        "length": 10,
                        "seconds": 1.25,
                    }

            out_dir = tmp_path / "binary_partial"
            out_dir.mkdir()
            b = _PartialFailBinarizer(out_dir)
            b.process_dataset("valid", num_workers=0, apply_augmentation=False)

            captured = capsys.readouterr()
            assert "DS-BIN-002" in captured.out
            assert "[TH]" in captured.out
            assert "[EN]" in captured.out
            assert "2/3" in captured.out

            meta_path = out_dir / "valid.meta"
            assert meta_path.exists()
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            assert meta["names"] == ["ok1", "ok2"]
            assert meta["lengths"] == [10, 10]
        finally:
            cleanup()

    def test_process_releases_caches_between_valid_and_train_and_handles_safe_aug_args(self, tmp_path):
        mod, cleanup = _import_base_binarizer_with_lightweight_stubs()
        try:
            dict_file = tmp_path / "dict_th.txt"
            dict_file.write_text("a\ta\n", encoding="utf-8")
            hparams.clear()
            hparams["dictionaries"] = {"th": str(dict_file)}

            events = []

            class _OrderCheckBinarizer(mod.BaseBinarizer):
                def __init__(self, out_dir: Path):
                    self.datasets = [
                        {
                            "raw_data_dir": str(tmp_path),
                            "speaker": "spk0",
                            "language": "th",
                            "test_prefixes": ["v0"],
                        }
                    ]
                    self.binary_data_dir = out_dir
                    self.data_attrs = []
                    self.binarization_args = {"num_workers": 2}
                    # Malformed/partial augmentation_args entries must not raise KeyError/TypeError
                    self.augmentation_args = {
                        "broken_none": None,
                        "missing_enabled": {"scale": 1.0},
                        "disabled_entry": {"enabled": False},
                    }
                    self.spk_map = {"spk0": 0}
                    self.lang_map = {"th": 1}
                    self.items = {}

                def load_meta_data(self, raw_data_dir, ds_id, spk, lang):
                    return {
                        f"{ds_id}:v0": {"ph_seq": [1]},
                        f"{ds_id}:t0": {"ph_seq": [1]},
                    }

                def check_coverage(self):
                    events.append("check_coverage")

                def _release_split_caches(self):
                    events.append("release_caches")

                def process_dataset(self, prefix, num_workers=0, apply_augmentation=False):
                    events.append((prefix, num_workers, apply_augmentation))

            out_dir = tmp_path / "binary_order"
            b = _OrderCheckBinarizer(out_dir)
            b.process()

            assert events == [
                "check_coverage",
                ("valid", 0, False),
                "release_caches",
                ("train", 2, False),
                "release_caches",
            ]
        finally:
            cleanup()

    def test_orphan_utils_base_binarizer_deleted(self):
        assert not (REPO_ROOT / "utils" / "base_binarizer.py").exists()


# ---------------------------------------------------------------------------
# 4. Bilingual Output Format & Static Contract Invariants (BM-06, BM-08, BM-09)
# ---------------------------------------------------------------------------


class TestBilingualFormatAndModuleContracts:
    def test_bilingual_error_format_structure(self):
        msg = format_bilingual_error(
            "ทดสอบข้อความไทย",
            "Test English message",
            code="DS-BIN-001",
            source="tests/unit/test_m1_mp_binarize.py:1",
            fix_th="วิธีแก้ภาษาไทย",
            fix_en="English fix action",
        )
        assert "[❌ ERROR]" in msg
        assert "[DS-BIN-001]" in msg
        assert "[tests/unit/test_m1_mp_binarize.py:1]" in msg
        assert "[TH] ทดสอบข้อความไทย" in msg
        assert "[EN] Test English message" in msg
        assert "[แก้ปัญหา / Fix-TH] วิธีแก้ภาษาไทย" in msg
        assert "[Action   / Fix-EN] English fix action" in msg

    def test_no_eval_in_utils_hparams(self):
        src = (REPO_ROOT / "utils" / "hparams.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        eval_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "eval"
        ]
        assert eval_calls == [], f"Found forbidden eval() calls in utils/hparams.py at lines {eval_calls}"

    def test_cache_clear_helpers_and_thread_safety_contracts(self):
        pe_src = (REPO_ROOT / "modules" / "pe" / "__init__.py").read_text(encoding="utf-8")
        assert "def clear_pe_cache(" in pe_src
        assert "_get_pitch_extractor.cache_clear()" in pe_src

        dw_src = (REPO_ROOT / "utils" / "decomposed_waveform.py").read_text(encoding="utf-8")
        assert "def clear_sep_cache(" in dw_src
        assert "_get_sep_model.cache_clear()" in dw_src

        rmvpe_src = (REPO_ROOT / "modules" / "pe" / "rmvpe" / "inference.py").read_text(encoding="utf-8")
        assert "threading.Lock()" in rmvpe_src
        assert "weights_only=False" in rmvpe_src
        rmvpe_tree = ast.parse(rmvpe_src)
        rmvpe_cls = next(
            n for n in rmvpe_tree.body if isinstance(n, ast.ClassDef) and n.name == "RMVPE"
        )
        infer_fn = next(
            n for n in rmvpe_cls.body if isinstance(n, ast.FunctionDef) and n.name == "infer_from_audio"
        )
        assert any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "no_grad"
            for d in infer_fn.decorator_list
        ), "RMVPE.infer_from_audio must be decorated with @torch.no_grad()"

        bu_src = (REPO_ROOT / "utils" / "binarizer_utils.py").read_text(encoding="utf-8")
        assert "_STFT_CACHE_LOCK = threading.Lock()" in bu_src
        assert "with _STFT_CACHE_LOCK:" in bu_src

        stretch_src = (REPO_ROOT / "augmentation" / "spec_stretch.py").read_text(encoding="utf-8")
        stretch_tree = ast.parse(stretch_src)
        stretch_cls = next(
            n
            for n in stretch_tree.body
            if isinstance(n, ast.ClassDef) and n.name == "SpectrogramStretchAugmentation"
        )
        proc_fn = next(
            n for n in stretch_cls.body if isinstance(n, ast.FunctionDef) and n.name == "process_item"
        )
        assert any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "no_grad"
            for d in proc_fn.decorator_list
        ), "SpectrogramStretchAugmentation.process_item must be decorated with @torch.no_grad()"

    def test_binarizer_smooth_fallbacks_gc_throttle_plot_close_and_pythonpath_prepend(self):
        vb_src = (REPO_ROOT / "preprocessing" / "variance_binarizer.py").read_text(encoding="utf-8")
        for key in (
            "midi_smooth_width",
            "energy_smooth_width",
            "breathiness_smooth_width",
            "voicing_smooth_width",
            "tension_smooth_width",
        ):
            assert f"hparams['{key}']" not in vb_src
            assert f"hparams.get('{key}', 0.06)" in vb_src
        assert "plt.close(fig)" in vb_src
        assert "def reset_worker_globals(" in vb_src

        ab_src = (REPO_ROOT / "preprocessing" / "acoustic_binarizer.py").read_text(encoding="utf-8")
        for key in (
            "energy_smooth_width",
            "breathiness_smooth_width",
            "voicing_smooth_width",
            "tension_smooth_width",
        ):
            assert f"hparams['{key}']" not in ab_src
            assert f"hparams.get('{key}', 0.06)" in ab_src
        assert "self._processed_count % 50 == 0" in ab_src
        assert "def reset_worker_globals(" in ab_src

        bin_src = (REPO_ROOT / "scripts" / "binarize.py").read_text(encoding="utf-8")
        assert "os.pathsep" in bin_src
        assert "os.environ['PYTHONPATH'] = str(root_dir)" not in bin_src
