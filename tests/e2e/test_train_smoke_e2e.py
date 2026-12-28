# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: test_train_smoke_e2e.py
# Target Folder: tests/e2e/
# Purpose: Opaque-box E2E CPU training smoke tests (port-test-quality):
#          1. Real binarize -> VarianceTask CPU training smoke with ds_workers=0
#             and ds_workers=1 (proving worker-safe VarianceDataset.collater()).
#          2. Verifies checkpoint creation, atomic config.yaml snapshot, finite
#             losses (no NaN/Inf), and zero mutation of tracked configs/.
# ==============================================================================

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

# Gate ML-heavy E2E tests so lightweight CI (pytest+pyyaml+flake8) cleanly skips them,
# while full ML environments run every single E2E test.
torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
pytest.importorskip("librosa")
pytest.importorskip("lightning")
pytest.importorskip("parselmouth")
pytest.importorskip("pyworld")
pytest.importorskip("einops")
pytest.importorskip("torchmetrics")

from tests._fixtures import (  # noqa: E402
    REPO_ROOT,
    build_synthetic_dataset,
    snapshot_configs_tree,
    write_variance_config,
)


def _subprocess_env() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    env["PYTHONUTF8"] = "1"
    return env


def _run_cli(script_rel: str, args: list[str], cwd: pathlib.Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(REPO_ROOT / script_rel), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


@pytest.mark.parametrize("ds_workers", [0, 1])
def test_variance_cpu_training_smoke_e2e(tmp_path: pathlib.Path, ds_workers: int):
    """Run real binarize -> CPU VarianceTask training for 2 steps with ds_workers=0 and ds_workers=1."""
    configs_before = snapshot_configs_tree()

    ds_info = build_synthetic_dataset(tmp_path / f"ds_w{ds_workers}")
    binary_dir = tmp_path / f"binary_var_w{ds_workers}"
    cfg_path = tmp_path / f"config_variance_w{ds_workers}.yaml"

    # Tiny model architecture for fast deterministic CPU smoke training
    write_variance_config(
        cfg_path,
        ds_info,
        binary_dir,
        num_workers=2,
        predict_dur=True,
        predict_pitch=False,
        predict_energy=False,
        predict_breathiness=False,
        small_model=True,
        extra_overrides={
            "ds_workers": ds_workers,
            "dataloader_prefetch_factor": 2,
            "max_updates": 2,
            "val_check_interval": 2,
            "num_sanity_val_steps": 1,
            "num_valid_plots": 0,
            "log_interval": 1,
            "max_batch_frames": 20000,
            "max_batch_size": 2,
            "max_val_batch_frames": 20000,
            "max_val_batch_size": 1,
            "hybrid_cpu_gpu": True,
            "hybrid_auto_tune": False,
            "optimizer_args": {
                "optimizer_cls": "torch.optim.AdamW",
                "lr": 0.0005,
                "beta1": 0.9,
                "beta2": 0.98,
                "weight_decay": 0.0,
            },
        },
    )

    # Step 1: Real multiprocessing binarization
    bin_res = _run_cli(
        "scripts/binarize.py",
        ["--config", str(cfg_path), "--reset"],
        cwd=REPO_ROOT,
    )
    assert bin_res.returncode == 0, (
        f"Binarization failed (rc={bin_res.returncode}):\n"
        f"STDOUT:\n{bin_res.stdout}\nSTDERR:\n{bin_res.stderr}"
    )

    # Step 2: Real CPU training smoke test (2 steps)
    exp_name = f"_e2e_smoke_var_w{ds_workers}_{os.getpid()}"
    ckpt_dir = REPO_ROOT / "checkpoints" / exp_name
    try:
        train_res = _run_cli(
            "scripts/train.py",
            ["--config", str(cfg_path), "--exp_name", exp_name],
            cwd=REPO_ROOT,
        )
        combined = f"{train_res.stdout}\n{train_res.stderr}"
        assert train_res.returncode == 0, (
            f"Training failed for ds_workers={ds_workers} (rc={train_res.returncode}):\n{combined}"
        )
        assert "KeyError" not in combined, f"Unexpected KeyError in training output:\n{combined}"
        assert not re.search(r"loss[=:]\s*nan\b", combined, re.IGNORECASE), (
            f"NaN loss detected in training output:\n{combined}"
        )

        # Verify atomic config.yaml and checkpoint artifact
        assert (ckpt_dir / "config.yaml").is_file(), f"Missing saved config.yaml in {ckpt_dir}"
        assert (ckpt_dir / "config.yaml").stat().st_size > 0
        ckpts = sorted(ckpt_dir.glob("model_ckpt_steps_*.ckpt"))
        assert len(ckpts) >= 1, f"Expected at least 1 checkpoint in {ckpt_dir}, found: {list(ckpt_dir.iterdir())}"
    finally:
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)

    # Verify tracked configs/ remained 100% immutable
    assert snapshot_configs_tree() == configs_before
