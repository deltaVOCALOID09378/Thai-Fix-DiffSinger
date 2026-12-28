# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: test_binarize_mp_e2e.py
# Target Folder: tests/e2e/
# Purpose: Opaque-box E2E tests for VarianceBinarizer and AcousticBinarizer
#          under Python 3.13 real `spawn` multiprocessing (num_workers=2),
#          verifying exact HDF5 .data/.meta payloads, zero KeyError:
#          'audio_sample_rate', zero mutation of tracked configs/, and
#          fail-fast bilingual BinarizationError (DS-BIN-001).
# ==============================================================================

from __future__ import annotations

import json
import os
import pathlib
import pickle
import subprocess
import sys

import pytest

# Gate ML-heavy E2E tests so lightweight CI (pytest/pyyaml/flake8 only) cleanly skips them.
pytest.importorskip("torch")
np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("librosa")
pytest.importorskip("parselmouth")
pytest.importorskip("pyworld")
pytest.importorskip("matplotlib")

from tests._fixtures import (  # noqa: E402
    REPO_ROOT,
    build_corrupt_dataset,
    build_synthetic_dataset,
    snapshot_configs_tree,
    write_acoustic_config,
    write_variance_config,
)


def _subprocess_env() -> dict:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    env["PYTHONUTF8"] = "1"
    env["MPLBACKEND"] = "Agg"
    return env


def _run_binarize_cli(config_path: pathlib.Path, cwd: pathlib.Path, reset: bool = True) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "binarize.py"),
        "--config",
        str(config_path),
    ]
    if reset:
        cmd.append("--reset")
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=240,
    )


def test_variance_binarize_mp_spawn_e2e(tmp_path: pathlib.Path):
    """Exact Colab Py3.13 regression test: VarianceBinarizer via scripts/binarize.py with num_workers=2."""
    before_configs = snapshot_configs_tree()

    dataset = build_synthetic_dataset(tmp_path / "variance_ds")
    binary_dir = tmp_path / "binary_variance"
    cfg_path = write_variance_config(
        tmp_path / "config_variance.yaml",
        dataset,
        binary_dir,
        num_workers=2,
        prefer_ds=False,
        predict_dur=True,
        predict_pitch=True,
        predict_energy=True,
        predict_breathiness=True,
    )

    proc = _run_binarize_cli(cfg_path, cwd=tmp_path, reset=True)
    combined_output = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, (
        f"scripts/binarize.py failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "KeyError" not in combined_output, f"Unexpected KeyError in binarization output:\n{combined_output}"
    assert "audio_sample_rate" not in proc.stderr, f"Unexpected audio_sample_rate error:\n{proc.stderr}"

    # Verify exact metadata maps & summary artifacts
    assert json.loads((binary_dir / "spk_map.json").read_text(encoding="utf-8")) == {
        dataset["speaker"]: 0
    }
    assert json.loads((binary_dir / "lang_map.json").read_text(encoding="utf-8")) == {
        dataset["language"]: 1
    }
    assert (binary_dir / f"dictionary-{dataset['language']}.txt").is_file()
    assert (binary_dir / "phoneme_distribution.jpg").stat().st_size > 0
    assert (binary_dir / "midi_distribution.jpg").stat().st_size > 0

    expected_counts = {
        "valid": len(dataset["valid_names"]),
        "train": len(dataset["train_names"]),
    }
    required_keys = {
        "spk_id",
        "tokens",
        "ph_dur",
        "ph2word",
        "midi",
        "mel2ph",
        "note_midi",
        "note_rest",
        "note_dur",
        "mel2note",
        "base_pitch",
        "pitch",
        "uv",
        "energy",
        "breathiness",
    }

    for split, expected_n in expected_counts.items():
        data_path = binary_dir / f"{split}.data"
        meta_path = binary_dir / f"{split}.meta"
        assert data_path.is_file() and data_path.stat().st_size > 0
        assert meta_path.is_file() and meta_path.stat().st_size > 0

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        assert len(meta["lengths"]) == expected_n
        assert all(int(L) > 50 for L in meta["lengths"]), f"Unexpected short lengths in {split}: {meta['lengths']}"
        if split == "valid":
            assert meta["names"] == dataset["valid_names"]

        with h5py.File(data_path, "r") as h5f:
            assert len(h5f.keys()) == expected_n, (
                f"Expected exactly {expected_n} HDF5 items in {split}.data, got {len(h5f.keys())}"
            )
            assert sorted(int(k) for k in h5f.keys()) == list(range(expected_n))

            for idx in range(expected_n):
                grp = h5f[str(idx)]
                present_keys = set(grp.keys())
                missing = required_keys - present_keys
                assert not missing, f"Missing HDF5 keys in {split}[{idx}]: {sorted(missing)}"

                length = int(meta["lengths"][idx])
                tokens = grp["tokens"][()]
                ph_dur = grp["ph_dur"][()]
                mel2ph = grp["mel2ph"][()]
                pitch = grp["pitch"][()]
                uv = grp["uv"][()]
                energy = grp["energy"][()]
                breathiness = grp["breathiness"][()]

                assert tokens.ndim == 1 and tokens.shape == ph_dur.shape and len(tokens) >= 6
                assert int(ph_dur.sum()) == length
                assert mel2ph.shape == (length,)
                assert int(mel2ph.min()) >= 1 and int(mel2ph.max()) == len(tokens)
                assert pitch.shape == (length,) and np.isfinite(pitch).all()
                assert not bool(np.asarray(uv, dtype=bool).all()), "Synthetic voiced WAV should not be 100% unvoiced"
                # Synthetic notes are C4 (60) .. A4 (69); extracted MIDI must be in singing range
                assert 52.0 <= float(np.median(pitch)) <= 76.0, (
                    f"Unexpected median MIDI pitch in {split}[{idx}]: {float(np.median(pitch))}"
                )
                assert energy.shape == (length,) and np.isfinite(energy).all()
                assert breathiness.shape == (length,) and np.isfinite(breathiness).all()

    # Zero mutation of tracked configs/
    assert snapshot_configs_tree() == before_configs


def test_acoustic_binarize_mp_spawn_e2e(tmp_path: pathlib.Path):
    """AcousticBinarizer via scripts/binarize.py with num_workers=2 produces exact HDF5 mel/f0/variance datasets."""
    before_configs = snapshot_configs_tree()

    dataset = build_synthetic_dataset(tmp_path / "acoustic_ds")
    binary_dir = tmp_path / "binary_acoustic"
    cfg_path = write_acoustic_config(
        tmp_path / "config_acoustic.yaml",
        dataset,
        binary_dir,
        num_workers=2,
        extra_overrides={
            "use_energy_embed": True,
            "use_breathiness_embed": True,
        },
    )

    proc = _run_binarize_cli(cfg_path, cwd=tmp_path, reset=True)
    combined_output = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, (
        f"Acoustic scripts/binarize.py failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "KeyError" not in combined_output

    expected_counts = {
        "valid": len(dataset["valid_names"]),
        "train": len(dataset["train_names"]),
    }
    required_keys = {"spk_id", "mel", "tokens", "mel2ph", "f0", "energy", "breathiness"}

    for split, expected_n in expected_counts.items():
        data_path = binary_dir / f"{split}.data"
        meta_path = binary_dir / f"{split}.meta"
        assert data_path.is_file() and data_path.stat().st_size > 0
        assert meta_path.is_file() and meta_path.stat().st_size > 0

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        assert len(meta["lengths"]) == expected_n

        with h5py.File(data_path, "r") as h5f:
            assert len(h5f.keys()) == expected_n
            for idx in range(expected_n):
                grp = h5f[str(idx)]
                missing = required_keys - set(grp.keys())
                assert not missing, f"Missing acoustic HDF5 keys in {split}[{idx}]: {sorted(missing)}"

                length = int(meta["lengths"][idx])
                mel = grp["mel"][()]
                f0 = grp["f0"][()]
                mel2ph = grp["mel2ph"][()]
                energy = grp["energy"][()]
                breathiness = grp["breathiness"][()]

                assert mel.shape == (length, 128) and np.isfinite(mel).all()
                assert f0.shape == (length,) and np.isfinite(f0).all()
                assert 200.0 <= float(np.median(f0)) <= 520.0
                assert mel2ph.shape == (length,)
                assert energy.shape == (length,) and np.isfinite(energy).all()
                assert breathiness.shape == (length,) and np.isfinite(breathiness).all()

    assert snapshot_configs_tree() == before_configs


def test_corrupt_wavs_fail_fast_with_bilingual_binarization_error(tmp_path: pathlib.Path):
    """All corrupt WAVs must trigger fail-fast BinarizationError (DS-BIN-001) with [TH]/[EN] diagnostics."""
    from basics.base_binarizer import BinarizationError
    from preprocessing.acoustic_binarizer import AcousticBinarizer
    from preprocessing.variance_binarizer import VarianceBinarizer
    from utils.hparams import hparams, set_hparams

    corrupt_ds = build_corrupt_dataset(tmp_path / "corrupt_ds", missing_wavs=False)

    # 1. VarianceBinarizer in-process fail-fast check (DS-BIN-001)
    var_bin_dir = tmp_path / "corrupt_bin_var"
    var_cfg = write_variance_config(
        tmp_path / "corrupt_var.yaml",
        corrupt_ds,
        var_bin_dir,
        num_workers=2,
        predict_energy=False,
        predict_breathiness=False,
    )
    saved_hparams = dict(hparams)
    try:
        set_hparams(config=str(var_cfg), print_hparams=False, global_hparams=True)
        with pytest.raises(BinarizationError) as exc_info:
            VarianceBinarizer().process()
        err_text = str(exc_info.value)
        assert "[DS-BIN-001]" in err_text
        assert "[TH]" in err_text
        assert "[EN]" in err_text
        assert "[แก้ปัญหา / Fix-TH]" in err_text
        assert "[Action   / Fix-EN]" in err_text

        # 2. AcousticBinarizer in-process fail-fast check (DS-BIN-001)
        ac_bin_dir = tmp_path / "corrupt_bin_ac"
        ac_cfg = write_acoustic_config(
            tmp_path / "corrupt_ac.yaml",
            corrupt_ds,
            ac_bin_dir,
            num_workers=2,
        )
        set_hparams(config=str(ac_cfg), print_hparams=False, global_hparams=True)
        with pytest.raises(BinarizationError) as ac_exc_info:
            AcousticBinarizer().process()
        ac_err_text = str(ac_exc_info.value)
        assert "[DS-BIN-001]" in ac_err_text
        assert "[TH]" in ac_err_text
        assert "[EN]" in ac_err_text

        # 3. AcousticBinarizer missing WAVs check (DS-BIN-018)
        missing_ds = build_corrupt_dataset(tmp_path / "missing_ds", missing_wavs=True)
        miss_cfg = write_acoustic_config(
            tmp_path / "missing_ac.yaml",
            missing_ds,
            tmp_path / "missing_bin_ac",
            num_workers=2,
        )
        set_hparams(config=str(miss_cfg), print_hparams=False, global_hparams=True)
        with pytest.raises(FileNotFoundError) as miss_exc_info:
            AcousticBinarizer().process()
        miss_err_text = str(miss_exc_info.value)
        assert "[DS-BIN-018]" in miss_err_text
        assert "[TH]" in miss_err_text
        assert "[EN]" in miss_err_text
    finally:
        hparams.clear()
        hparams.update(saved_hparams)

    # 4. CLI subprocess check: scripts/binarize.py exits non-zero and prints DS-BIN-001 + [TH]/[EN]
    proc = _run_binarize_cli(var_cfg, cwd=tmp_path, reset=True)
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode != 0
    assert "[DS-BIN-001]" in combined
    assert "[TH]" in combined
    assert "[EN]" in combined
