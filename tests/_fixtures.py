# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: _fixtures.py
# Target Folder: tests/
# Purpose: Shared opaque-box E2E test fixtures: synthetic voiced singing WAV
#          builders (pure stdlib), transcriptions.csv & phoneme dictionary
#          builders, thin per-project Variance/Acoustic YAML builders, and
#          tracked configs/ immutability snapshots.
# ==============================================================================

from __future__ import annotations

import csv
import hashlib
import math
import pathlib
import struct
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent

# Minimal valid word -> phoneme dictionary covering all synthetic utterances.
MINIMAL_DICT_ENTRIES: Dict[str, List[str]] = {
    "ka": ["k", "a"],
    "ta": ["t", "a"],
    "na": ["n", "a"],
    "ma": ["m", "a"],
    "sa": ["s", "a"],
}

# Standard singing pitches (Hz) for synthetic voiced utterances so Parselmouth
# and PyWorld extract real, continuous, finite F0 and harmonic/aperiodic curves.
NOTE_FREQUENCIES_HZ: Dict[str, float] = {
    "C4": 261.6256,
    "D4": 293.6648,
    "E4": 329.6276,
    "F4": 349.2282,
    "G4": 391.9954,
    "A4": 440.0000,
}

# Deterministic synthetic utterance specifications (1 valid + 4 train by default)
# so num_workers=2 distributes multiple real chunks across spawned workers.
_DEFAULT_UTTERANCE_SPECS: List[Dict[str, Any]] = [
    {
        "stem": "valid_01",
        "split": "valid",
        "notes": [("C4", 0.35), ("D4", 0.35), ("E4", 0.35), ("C4", 0.35)],
        "syllables": ["ka", "ta", "na", "ma"],
    },
    {
        "stem": "train_01",
        "split": "train",
        "notes": [("D4", 0.35), ("E4", 0.35), ("F4", 0.35), ("D4", 0.35)],
        "syllables": ["ta", "na", "ma", "sa"],
    },
    {
        "stem": "train_02",
        "split": "train",
        "notes": [("E4", 0.32), ("F4", 0.32), ("G4", 0.32), ("E4", 0.32)],
        "syllables": ["na", "ma", "sa", "ka"],
    },
    {
        "stem": "train_03",
        "split": "train",
        "notes": [("C4", 0.40), ("E4", 0.40), ("G4", 0.40)],
        "syllables": ["ma", "sa", "ka"],
    },
    {
        "stem": "train_04",
        "split": "train",
        "notes": [("F4", 0.30), ("G4", 0.30), ("A4", 0.30), ("G4", 0.30)],
        "syllables": ["sa", "ka", "ta", "na"],
    },
]


def write_minimal_dictionary(dict_path: pathlib.Path) -> pathlib.Path:
    """Write a minimal valid DiffSinger word-to-phoneme dictionary (UTF-8)."""
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{word}\t{' '.join(phones)}"
        for word, phones in MINIMAL_DICT_ENTRIES.items()
    ]
    dict_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict_path


def synthesize_voiced_wav(
    wav_path: pathlib.Path,
    note_freqs_and_durs: Sequence[Tuple[float, float]],
    sample_rate: int = 44100,
    amplitude: float = 0.45,
) -> pathlib.Path:
    """Synthesize a 16-bit mono 44.1 kHz voiced singing WAV using pure stdlib.

    Combines fundamental + 2nd/3rd/4th harmonics with gentle note transitions
    and tiny deterministic breath noise so both Parselmouth F0 extraction and
    PyWorld CheapTrick/D4C harmonic-aperiodic decomposition succeed cleanly.
    """
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    total_dur = sum(dur for _, dur in note_freqs_and_durs)
    total_samples = max(1, int(round(total_dur * sample_rate)))

    samples = bytearray(total_samples * 2)
    phase = 0.0
    lcg_state = 123456789
    idx = 0
    fade_samples = max(1, int(0.01 * sample_rate))

    for seg_i, (freq_hz, dur_sec) in enumerate(note_freqs_and_durs):
        if seg_i == len(note_freqs_and_durs) - 1:
            seg_samples = total_samples - idx
        else:
            seg_samples = int(round(dur_sec * sample_rate))
        seg_samples = max(0, min(seg_samples, total_samples - idx))

        phase_inc = 2.0 * math.pi * float(freq_hz) / float(sample_rate)
        for _ in range(seg_samples):
            # Subtle deterministic breath noise (~0.004) for stable PyWorld D4C
            lcg_state = (1103515245 * lcg_state + 12345) & 0x7FFFFFFF
            noise = ((lcg_state / 0x3FFFFFFF) - 1.0) * 0.004

            # Global fade-in / fade-out envelope (10ms)
            env = 1.0
            if idx < fade_samples:
                env = idx / float(fade_samples)
            elif idx >= total_samples - fade_samples:
                env = max(0.0, (total_samples - 1 - idx) / float(fade_samples))

            # Rich harmonic vocal-like tone (F0 + 2*F0 + 3*F0 + 4*F0)
            harmonic = (
                0.55 * math.sin(phase)
                + 0.25 * math.sin(2.0 * phase)
                + 0.13 * math.sin(3.0 * phase)
                + 0.07 * math.sin(4.0 * phase)
            )
            val = max(-0.98, min(0.98, (harmonic * amplitude + noise) * env))
            pcm = int(round(val * 32767.0))
            struct.pack_into("<h", samples, idx * 2, pcm)
            phase += phase_inc
            if phase > 2.0 * math.pi:
                phase -= 2.0 * math.pi
            idx += 1

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))

    return wav_path


def _utterance_row_from_spec(spec: Dict[str, Any]) -> Tuple[Dict[str, str], List[Tuple[float, float]]]:
    """Convert an utterance spec into a transcriptions.csv row and (Hz, dur) pairs."""
    ph_seq: List[str] = []
    ph_dur: List[float] = []
    ph_num: List[int] = []
    note_seq: List[str] = []
    note_dur: List[float] = []
    freq_durs: List[Tuple[float, float]] = []

    for (note_name, dur_sec), syllable in zip(spec["notes"], spec["syllables"]):
        phones = MINIMAL_DICT_ENTRIES[syllable]
        assert len(phones) == 2, f"Expected CV syllable with 2 phonemes, got {syllable}: {phones}"
        consonant_dur = round(dur_sec * 0.2, 4)
        vowel_dur = round(dur_sec - consonant_dur, 4)
        ph_seq.extend(phones)
        ph_dur.extend([consonant_dur, vowel_dur])
        ph_num.append(len(phones))
        note_seq.append(note_name)
        note_dur.append(round(dur_sec, 4))
        freq_durs.append((NOTE_FREQUENCIES_HZ[note_name], dur_sec))

    row = {
        "name": spec["stem"],
        "ph_seq": " ".join(ph_seq),
        "ph_dur": " ".join(f"{d:.4f}" for d in ph_dur),
        "ph_num": " ".join(str(n) for n in ph_num),
        "note_seq": " ".join(note_seq),
        "note_dur": " ".join(f"{d:.4f}" for d in note_dur),
    }
    return row, freq_durs


def build_synthetic_dataset(
    root_dir: pathlib.Path,
    *,
    speaker: str = "e2e_singer",
    language: str = "th",
    sample_rate: int = 44100,
) -> Dict[str, Any]:
    """Create a complete synthetic singing dataset (WAVs + CSV + dictionary) under root_dir."""
    raw_dir = root_dir / "raw"
    wavs_dir = raw_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    dict_path = write_minimal_dictionary(root_dir / "dictionary.txt")

    rows: List[Dict[str, str]] = []
    valid_names: List[str] = []
    train_names: List[str] = []

    for spec in _DEFAULT_UTTERANCE_SPECS:
        row, freq_durs = _utterance_row_from_spec(spec)
        wav_path = wavs_dir / f"{spec['stem']}.wav"
        synthesize_voiced_wav(wav_path, freq_durs, sample_rate=sample_rate)
        rows.append(row)
        if spec["split"] == "valid":
            valid_names.append(spec["stem"])
        else:
            train_names.append(spec["stem"])

    csv_path = raw_dir / "transcriptions.csv"
    fieldnames = ["name", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "root_dir": root_dir,
        "raw_data_dir": raw_dir,
        "wavs_dir": wavs_dir,
        "csv_path": csv_path,
        "dict_path": dict_path,
        "speaker": speaker,
        "language": language,
        "valid_names": valid_names,
        "train_names": train_names,
        "test_prefixes": list(valid_names),
        "rows": rows,
    }


def build_corrupt_dataset(
    root_dir: pathlib.Path,
    *,
    speaker: str = "corrupt_singer",
    language: str = "th",
    missing_wavs: bool = False,
) -> Dict[str, Any]:
    """Create a dataset whose WAVs are corrupt (or missing) for fail-fast error testing."""
    raw_dir = root_dir / "raw"
    wavs_dir = raw_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    dict_path = write_minimal_dictionary(root_dir / "dictionary.txt")

    specs = _DEFAULT_UTTERANCE_SPECS[:3]  # 1 valid + 2 train
    rows: List[Dict[str, str]] = []
    valid_names: List[str] = []
    train_names: List[str] = []

    for spec in specs:
        row, _ = _utterance_row_from_spec(spec)
        rows.append(row)
        if not missing_wavs:
            # Write truncated/corrupt non-WAV bytes so load_meta_data accepts the path
            # and every item fails inside process_item -> triggers DS-BIN-001.
            (wavs_dir / f"{spec['stem']}.wav").write_bytes(b"NOT_A_VALID_RIFF_WAV_PAYLOAD")
        if spec["split"] == "valid":
            valid_names.append(spec["stem"])
        else:
            train_names.append(spec["stem"])

    csv_path = raw_dir / "transcriptions.csv"
    fieldnames = ["name", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "root_dir": root_dir,
        "raw_data_dir": raw_dir,
        "wavs_dir": wavs_dir,
        "csv_path": csv_path,
        "dict_path": dict_path,
        "speaker": speaker,
        "language": language,
        "valid_names": valid_names,
        "train_names": train_names,
        "test_prefixes": list(valid_names),
        "rows": rows,
    }


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def write_variance_config(
    config_path: pathlib.Path,
    dataset_info: Dict[str, Any],
    binary_data_dir: pathlib.Path,
    *,
    num_workers: int = 2,
    prefer_ds: bool = False,
    predict_dur: bool = True,
    predict_pitch: bool = True,
    predict_energy: bool = True,
    predict_breathiness: bool = True,
    small_model: bool = False,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Write a thin per-project Variance YAML config under tmp_path (never touches configs/)."""
    lang = dataset_info["language"]
    cfg: Dict[str, Any] = {
        "base_config": ["configs/variance.yaml"],
        "dictionaries": {lang: str(dataset_info["dict_path"])},
        "datasets": [
            {
                "raw_data_dir": str(dataset_info["raw_data_dir"]),
                "speaker": dataset_info["speaker"],
                "spk_id": 0,
                "language": lang,
                "test_prefixes": list(dataset_info["test_prefixes"]),
            }
        ],
        "binary_data_dir": str(binary_data_dir),
        "use_spk_id": False,
        "num_spk": 1,
        "use_lang_id": False,
        "num_lang": 1,
        "pe": "parselmouth",
        "hnsep": "world",
        "binarization_args": {
            "num_workers": int(num_workers),
            "prefer_ds": bool(prefer_ds),
        },
        "predict_dur": bool(predict_dur),
        "predict_pitch": bool(predict_pitch),
        "predict_energy": bool(predict_energy),
        "predict_breathiness": bool(predict_breathiness),
        "predict_voicing": False,
        "predict_tension": False,
        "hybrid_cpu_gpu": False,
        "hybrid_auto_tune": False,
        "pl_trainer_accelerator": "cpu",
        "pl_trainer_devices": 1,
        "pl_trainer_precision": "32-true",
        "pl_trainer_strategy": {"name": "auto"},
    }
    if small_model:
        cfg = _deep_merge(
            cfg,
            {
                "hidden_size": 64,
                "enc_layers": 2,
                "num_heads": 2,
                "dur_prediction_args": {
                    "hidden_size": 64,
                    "dur_num_blocks": 2,
                    "dur_num_heads": 2,
                    "dur_radius": 4,
                    "dur_ffn_mult": 2,
                },
                "melody_encoder_args": {
                    "hidden_size": 64,
                    "enc_layers": 2,
                },
                "pitch_prediction_args": {
                    "repeat_bins": 16,
                    "backbone_args": {
                        "num_layers": 2,
                        "num_channels": 64,
                    },
                },
                "variances_prediction_args": {
                    "total_repeat_bins": 16,
                    "backbone_args": {
                        "num_layers": 2,
                        "num_channels": 64,
                    },
                },
                "sampling_steps": 2,
                "num_valid_plots": 1,
            },
        )
    if extra_overrides:
        cfg = _deep_merge(cfg, extra_overrides)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def write_acoustic_config(
    config_path: pathlib.Path,
    dataset_info: Dict[str, Any],
    binary_data_dir: pathlib.Path,
    *,
    num_workers: int = 2,
    small_model: bool = False,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Write a thin per-project Acoustic YAML config under tmp_path (never touches configs/)."""
    lang = dataset_info["language"]
    cfg: Dict[str, Any] = {
        "base_config": ["configs/acoustic.yaml"],
        "dictionaries": {lang: str(dataset_info["dict_path"])},
        "datasets": [
            {
                "raw_data_dir": str(dataset_info["raw_data_dir"]),
                "speaker": dataset_info["speaker"],
                "spk_id": 0,
                "language": lang,
                "test_prefixes": list(dataset_info["test_prefixes"]),
            }
        ],
        "binary_data_dir": str(binary_data_dir),
        "use_spk_id": False,
        "num_spk": 1,
        "use_lang_id": False,
        "num_lang": 1,
        "pe": "parselmouth",
        "hnsep": "world",
        "val_with_vocoder": False,
        "binarization_args": {
            "num_workers": int(num_workers),
        },
        "hybrid_cpu_gpu": False,
        "hybrid_auto_tune": False,
        "pl_trainer_accelerator": "cpu",
        "pl_trainer_devices": 1,
        "pl_trainer_precision": "32-true",
        "pl_trainer_strategy": {"name": "auto"},
    }
    if small_model:
        cfg = _deep_merge(
            cfg,
            {
                "hidden_size": 64,
                "enc_layers": 2,
                "num_heads": 2,
                "backbone_args": {
                    "num_layers": 2,
                    "num_channels": 64,
                    "kernel_size": 7,
                },
                "shallow_diffusion_args": {
                    "aux_decoder_args": {
                        "num_layers": 2,
                        "num_channels": 64,
                        "kernel_size": 5,
                    },
                },
                "sampling_steps": 2,
                "num_valid_plots": 1,
            },
        )
    if extra_overrides:
        cfg = _deep_merge(cfg, extra_overrides)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def snapshot_configs_tree() -> Dict[str, str]:
    """Return a deterministic {rel_path: sha256} map of all files under repo configs/."""
    configs_dir = REPO_ROOT / "configs"
    snap: Dict[str, str] = {}
    for path in sorted(configs_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(REPO_ROOT).as_posix()
            snap[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snap
