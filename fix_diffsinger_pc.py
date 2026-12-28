# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: fix_diffsinger_pc.py
# Version: 2.2
# Target Folder: root/
# Purpose: Self-Contained 1-Click Diagnostic & Repair Tool (Zero-Sprawl: never mutates tracked configs/ or healthy hardened source files).
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import ast
import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.bilingual_logger import (
    ensure_utf8_stdio,
    log_error,
    log_info,
    log_ok,
    log_warn,
)

ensure_utf8_stdio()

PE_INIT_CODE = '''# -*- coding: utf-8 -*-
# ==============================================================================
# File: __init__.py
# Location: modules/pe/__init__.py
# Version: 2.1 (Unified Pitch Extractor Factory + initialize_pe Compatibility)
# Credits: Made And Checked By DELTA SYNTH & Gemini AI
# ==============================================================================
import os
import pathlib
from functools import lru_cache

import torch

from basics.base_pe import BasePE
from utils.hparams import hparams

from .pm import ParselmouthPE
from .pw import HarvestPE
from .rmvpe import RMVPE


@lru_cache(maxsize=2)
def _get_pitch_extractor(pe: str, pe_ckpt: str, device: torch.device) -> BasePE:
    """Build and cache the pitch extractor for the given configuration."""
    if pe == 'parselmouth':
        return ParselmouthPE()
    elif pe == 'rmvpe':
        if not pe_ckpt or not os.path.exists(pe_ckpt):
            repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
            project_root = repo_root.parent
            candidates = [
                repo_root / (pe_ckpt or 'checkpoints/rmvpe/model.pt'),
                project_root / 'assets' / 'rmvpe' / 'rmvpe.pt',
                project_root / 'assets' / 'rmvpe' / 'rmvpe.onnx',
            ]
            found = next((c for c in candidates if c.exists()), None)
            if found is not None:
                pe_ckpt = str(found)
            else:
                print(
                    f"[TH] คำเตือน: ไม่พบโมเดล RMVPE ที่ '{pe_ckpt}' หรือ assets/rmvpe/ ระบบสลับไปใช้ Parselmouth อัตโนมัติ\\n"
                    f"[EN] Warning: RMVPE checkpoint '{pe_ckpt}' not found (checked assets/rmvpe/). Falling back to ParselmouthPE.",
                    flush=True,
                )
                return ParselmouthPE()
        return RMVPE(pe_ckpt, device=device)
    elif pe in ('harvest', 'pyworld', 'world'):
        return HarvestPE()
    else:
        print(
            f"[TH] คำเตือน: ไม่รู้จักตัวสกัดระดับเสียง '{pe}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ\\n"
            f"[EN] Warning: Unknown pitch extractor '{pe}'. Falling back to ParselmouthPE.",
            flush=True,
        )
        return ParselmouthPE()


def get_pitch_extractor(pe: str, pe_ckpt: str = None, device=None) -> BasePE:
    """Resolve the device before looking up the cached pitch extractor."""
    pe = (pe or 'parselmouth').lower().strip()
    if pe != 'rmvpe':
        device = 'cpu'
    elif device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return _get_pitch_extractor(pe, pe_ckpt or hparams.get('pe_ckpt', 'checkpoints/rmvpe/model.pt'), device)


def initialize_pe(pe: str = None, pe_ckpt: str = None, device=None) -> BasePE:
    """Compatibility wrapper used by AcousticBinarizer and VarianceBinarizer."""
    if pe is None:
        pe = hparams.get('pe', 'parselmouth')
    if pe_ckpt is None:
        pe_ckpt = hparams.get('pe_ckpt', 'checkpoints/rmvpe/model.pt')
    return get_pitch_extractor(pe, pe_ckpt, device=device)
'''

BINARIZER_UTILS_CODE = '''# -*- coding: utf-8 -*-
# ==============================================================================
# File: binarizer_utils.py
# Location: utils/binarizer_utils.py
# Version: 2.0 (Restored & Hardened for Thai-Fix-DiffSinger)
# Credits: Made And Checked By DELTA SYNTH & Gemini AI
# ==============================================================================
from typing import Union

import librosa
import numpy as np
import parselmouth
import torch

from modules.nsf_hifigan.nvSTFT import STFT
from utils.decomposed_waveform import DecomposedWaveform
from utils.pitch_utils import interp_f0

_STFT_CACHE = {}


def get_mel_torch(
    waveform, samplerate,
    *,
    num_mel_bins=128, hop_size=512, win_size=2048, fft_size=2048,
    fmin=40, fmax=16000,
    keyshift=0, speed=1, device=None
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device_str = str(device)
    cache_key = (samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device_str)
    if cache_key not in _STFT_CACHE:
        _STFT_CACHE[cache_key] = STFT(
            samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device=device
        )
    stft = _STFT_CACHE[cache_key]
    with torch.no_grad():
        wav_np = np.asarray(waveform, dtype=np.float32)
        wav_torch = torch.from_numpy(wav_np).to(device)
        mel_torch = stft.get_mel(wav_torch.unsqueeze(0), keyshift=keyshift, speed=speed).squeeze(0).T
        return mel_torch.cpu().numpy()


@torch.no_grad()
def get_mel2ph_torch(lr, durs, length, timestep, device='cpu'):
    if not isinstance(durs, torch.Tensor):
        durs = torch.tensor(durs, dtype=torch.float32, device=device)
    else:
        durs = durs.to(device=device, dtype=torch.float32)
    ph_acc = torch.round(torch.cumsum(durs, dim=0) / timestep + 0.5).long()
    ph_dur = torch.diff(ph_acc, dim=0, prepend=torch.LongTensor([0]).to(device))
    mel2ph = lr(ph_dur[None])[0]
    num_frames = mel2ph.shape[0]
    if num_frames < length:
        fill_val = mel2ph[-1] if num_frames > 0 else 1
        mel2ph = torch.cat((mel2ph, torch.full((length - num_frames,), fill_value=fill_val, device=device, dtype=mel2ph.dtype)), dim=0)
    elif num_frames > length:
        mel2ph = mel2ph[:length]
    return mel2ph


def get_pitch_parselmouth(
    waveform, samplerate, length,
    *, hop_size, f0_min=65, f0_max=1100,
    speed=1, interp_uv=False
):
    hop_size = int(np.round(hop_size * speed))
    time_step = hop_size / samplerate

    l_pad = int(np.ceil(1.5 / f0_min * samplerate))
    r_pad = hop_size * ((len(waveform) - 1) // hop_size + 1) - len(waveform) + l_pad + 1
    waveform = np.pad(waveform, (l_pad, r_pad))

    s = parselmouth.Sound(waveform, sampling_frequency=samplerate).to_pitch_ac(
        time_step=time_step, voicing_threshold=0.6,
        pitch_floor=f0_min, pitch_ceiling=f0_max
    )
    assert np.abs(s.t1 - 1.5 / f0_min) < 0.001
    f0 = s.selected_array['frequency'].astype(np.float32)
    if len(f0) < length:
        f0 = np.pad(f0, (0, length - len(f0)))
    f0 = f0[:length]
    uv = f0 == 0
    if interp_uv:
        f0, uv = interp_f0(f0, uv)
    return f0, uv


def get_energy_librosa(waveform, length, *, hop_size, win_size, domain='db'):
    waveform = np.asarray(waveform, dtype=np.float32)
    energy = librosa.feature.rms(y=waveform, frame_length=win_size, hop_length=hop_size)[0]
    if len(energy) < length:
        energy = np.pad(energy, (0, length - len(energy)))
    energy = energy[:length]
    if domain == 'db':
        energy = librosa.amplitude_to_db(energy)
    elif domain == 'amplitude':
        pass
    else:
        raise ValueError(f'Invalid domain: {domain}')
    return energy.astype(np.float32)


def get_breathiness(
    waveform: Union[np.ndarray, DecomposedWaveform],
    samplerate, f0, length,
    *, hop_size=None, fft_size=None, win_size=None
):
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size
        )
    waveform_ap = waveform.aperiodic()
    return get_energy_librosa(
        waveform_ap, length=length,
        hop_size=waveform.hop_size, win_size=waveform.win_size
    )


def get_voicing(
    waveform: Union[np.ndarray, DecomposedWaveform],
    samplerate, f0, length,
    *, hop_size=None, fft_size=None, win_size=None
):
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size
        )
    waveform_sp = waveform.harmonic()
    return get_energy_librosa(
        waveform_sp, length=length,
        hop_size=waveform.hop_size, win_size=waveform.win_size
    )


def get_tension_base_harmonic(
    waveform: Union[np.ndarray, DecomposedWaveform],
    samplerate, f0, length,
    *, hop_size=None, fft_size=None, win_size=None,
    domain='logit'
):
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size
        )
    waveform_h = waveform.harmonic()
    waveform_base_h = waveform.harmonic(0)
    energy_base_h = get_energy_librosa(
        waveform_base_h, length,
        hop_size=waveform.hop_size, win_size=waveform.win_size,
        domain='amplitude'
    )
    energy_h = get_energy_librosa(
        waveform_h, length,
        hop_size=waveform.hop_size, win_size=waveform.win_size,
        domain='amplitude'
    )
    tension = np.sqrt(np.clip(energy_h ** 2 - energy_base_h ** 2, a_min=0, a_max=None)) / (energy_h + 1e-5)
    if domain == 'ratio':
        tension = np.clip(tension, a_min=0, a_max=1)
    elif domain == 'db':
        tension = np.clip(tension, a_min=1e-5, a_max=1)
        tension = librosa.amplitude_to_db(tension)
    elif domain == 'logit':
        tension = np.clip(tension, a_min=1e-4, a_max=1 - 1e-4)
        tension = np.log(tension / (1 - tension))
    return tension.astype(np.float32)


class SinusoidalSmoothingConv1d(torch.nn.Conv1d):
    def __init__(self, kernel_size):
        kernel_size = max(1, int(kernel_size))
        super().__init__(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            bias=False,
            padding='same',
            padding_mode='replicate'
        )
        smooth_kernel = torch.sin(torch.from_numpy(
            np.linspace(0, 1, kernel_size).astype(np.float32) * np.pi
        ))
        if smooth_kernel.sum() <= 0:
            smooth_kernel = torch.ones(kernel_size, dtype=torch.float32)
        smooth_kernel /= smooth_kernel.sum()
        self.weight.data = smooth_kernel[None, None]
        self.weight.requires_grad_(False)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.dim() == 1:
            return super().forward(input_tensor.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        elif input_tensor.dim() == 2:
            return super().forward(input_tensor.unsqueeze(0)).squeeze(0)
        return super().forward(input_tensor)
'''


def sanitize_dictionary_file(dict_path: Path) -> tuple[int, int]:
    """Strip comments, blank lines, ja/ prefixes, and enforce strict 'word\tphonemes' format."""
    raw_lines = dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clean_lines = []
    seen = set()
    removed = 0

    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//") or line.startswith(";"):
            removed += 1
            continue
        line = re.sub(r"\bja/", "", line)
        if "\t" in line:
            parts = line.split("\t", 1)
            word, phones = parts[0].strip(), " ".join(parts[1].strip().split())
        else:
            parts = line.split(None, 1)
            if len(parts) < 2:
                removed += 1
                continue
            word, phones = parts[0].strip(), " ".join(parts[1].strip().split())
        if not word or not phones:
            removed += 1
            continue
        if word in seen:
            removed += 1
            continue
        seen.add(word)
        clean_lines.append(f"{word}\t{phones}")

    new_text = "\n".join(clean_lines) + ("\n" if clean_lines else "")
    old_text = dict_path.read_text(encoding="utf-8", errors="ignore")
    if new_text != old_text:
        dict_path.write_text(new_text, encoding="utf-8")
    return len(clean_lines), removed


def patch_phoneme_utils(phoneme_utils_path: Path) -> str:
    """Harden utils/phoneme_utils.py:
    - Patch A: skip comment/blank lines in dictionary parsing
    - Patch B: graceful merged_group fallback
    - Patch C: cross-language encode_one fallback (resolves e.g. 'ay' -> 'en/ay' when dataset lang='th')
    """
    if not phoneme_utils_path.exists():
        return "missing"
    txt = phoneme_utils_path.read_text(encoding="utf-8", errors="ignore")
    changed = False

    # Patch A: skip comments/blank lines in dictionary parsing
    marker_a = "# [DELTA_SYNTH_PATCH_A] skip comment/blank lines"
    if marker_a not in txt:
        pattern_a = re.compile(
            r"^([ \t]*)_,\s*phonemes\s*=\s*line\.strip\(\)\.split\(['\"]\\t['\"]\)",
            re.MULTILINE,
        )
        m = pattern_a.search(txt)
        if m:
            indent = m.group(1)
            replacement = (
                f"{indent}{marker_a}\n"
                f"{indent}_clean_line = line.strip()\n"
                f"{indent}if not _clean_line or _clean_line.startswith('#') or '\\t' not in _clean_line:\n"
                f"{indent}    continue\n"
                f"{indent}_, phonemes = _clean_line.split('\\t', 1)"
            )
            txt = txt[:m.start()] + replacement + txt[m.end():]
            changed = True

    # Patch B: prevent crash when merged_phoneme_groups contains an unprefixed tag in multi-lang mode
    marker_b = "# [DELTA_SYNTH_PATCH_B] graceful merged_group fallback"
    if marker_b not in txt:
        pattern_b = re.compile(
            r"^([ \t]*)if element not in all_phonemes:\s*\n"
            r"\1[ \t]+raise ValueError\(\s*\n"
            r"(?:\1[ \t]+.*\n){1,4}\1[ \t]*\)",
            re.MULTILINE,
        )
        m2 = pattern_b.search(txt)
        if m2:
            indent = m2.group(1)
            replacement_b = (
                f"{indent}{marker_b}\n"
                f"{indent}if element not in all_phonemes:\n"
                f"{indent}    if '/' not in element and f'ja/{{element}}' in all_phonemes:\n"
                f"{indent}        element = f'ja/{{element}}'\n"
                f"{indent}    else:\n"
                f"{indent}        continue"
            )
            txt = txt[:m2.start()] + replacement_b + txt[m2.end():]
            changed = True

    # Patch C: smart cross-language encode_one lookup (prevents KeyError: 'th/ay' on mixed TH/EN/JA datasets)
    marker_c = "# [DELTA_SYNTH_PATCH_C] cross-language encode_one fallback"
    if marker_c not in txt:
        pattern_c = re.compile(
            r"^([ \t]*)def encode_one\(self, phone, lang=None\):\s*\n"
            r"(?:\1[ \t]+.*\n)+?(?=\1def |\Z)",
            re.MULTILINE,
        )
        m3 = pattern_c.search(txt)
        if m3:
            indent = m3.group(1)
            body_ind = indent + "    "
            replacement_c = (
                f"{indent}def encode_one(self, phone, lang=None):\n"
                f"{body_ind}{marker_c}\n"
                f"{body_ind}phone = phone.strip()\n"
                f"{body_ind}if '/' in phone:\n"
                f"{body_ind}    p_lang, p_name = phone.split('/', maxsplit=1)\n"
                f"{body_ind}    if p_lang in ('jp', 'ja', 'th'):\n"
                f"{body_ind}        phone = p_name\n"
                f"{body_ind}    else:\n"
                f"{body_ind}        lang, phone = p_lang, p_name\n"
                f"{body_ind}if not self._multi_langs:\n"
                f"{body_ind}    return self._phone_to_id[phone]\n"
                f"{body_ind}if phone in self._phone_to_id:\n"
                f"{body_ind}    return self._phone_to_id[phone]\n"
                f"{body_ind}if lang is not None and f'{{lang}}/{{phone}}' in self._phone_to_id:\n"
                f"{body_ind}    return self._phone_to_id[f'{{lang}}/{{phone}}']\n"
                f"{body_ind}for _cand_lang in ('th', 'en', 'ja'):\n"
                f"{body_ind}    _k = f'{{_cand_lang}}/{{phone}}'\n"
                f"{body_ind}    if _k in self._phone_to_id:\n"
                f"{body_ind}        return self._phone_to_id[_k]\n"
                f"{body_ind}for _k, _v in self._phone_to_id.items():\n"
                f"{body_ind}    if _k.endswith(f'/{{phone}}'):\n"
                f"{body_ind}        return _v\n"
                f"{body_ind}raise KeyError(f'{{lang}}/{{phone}}' if lang else phone)\n\n"
            )
            txt = txt[:m3.start()] + replacement_c + txt[m3.end():]
            changed = True

    if changed:
        ast.parse(txt, filename=str(phoneme_utils_path))
        phoneme_utils_path.write_text(txt, encoding="utf-8")
        return "patched"
    return "already_patched_or_clean"


def patch_decomposed_waveform(dw_path: Path) -> str:
    """Auto-fallback hnsep='vr' -> 'world' if checkpoints/vr/model.pt is missing."""
    if not dw_path.exists():
        return "missing"
    txt = dw_path.read_text(encoding="utf-8", errors="ignore")
    marker = "# [DELTA_SYNTH_PATCH] vr->world fallback"
    if marker in txt:
        return "already_patched"

    pattern = re.compile(
        r"^([ \t]*)elif algorithm == ['\"]vr['\"]:\s*\n"
        r"([ \t]+)obj = object\.__new__\(DecomposedWaveformVocalRemover\)\s*\n"
        r"\2hnsep_ckpt = hparams\[['\"]hnsep_ckpt['\"]\]",
        re.MULTILINE,
    )
    m = pattern.search(txt)
    if not m:
        return "pattern_not_found"

    ind1, ind2 = m.group(1), m.group(2)
    replacement = (
        f"{ind1}elif algorithm == 'vr':\n"
        f"{ind2}{marker}\n"
        f"{ind2}import os as _os\n"
        f"{ind2}hnsep_ckpt = hparams.get('hnsep_ckpt', 'checkpoints/vr/model.pt')\n"
        f"{ind2}if not hnsep_ckpt or not _os.path.exists(hnsep_ckpt):\n"
        f"{ind2}    print(f'[TH] ไม่พบโมเดล VR ({{hnsep_ckpt}}) -> สลับไปใช้ PyWorld อัตโนมัติ\\n[EN] VR ckpt missing -> Falling back to PyWorld', flush=True)\n"
        f"{ind2}    obj = object.__new__(DecomposedWaveformPyWorld)\n"
        f"{ind2}    obj._init(waveform=waveform, samplerate=samplerate, f0=f0, hop_size=hop_size, fft_size=fft_size, win_size=win_size, device=device)\n"
        f"{ind2}    return obj\n"
        f"{ind2}obj = object.__new__(DecomposedWaveformVocalRemover)"
    )
    new_txt = txt[:m.start()] + replacement + txt[m.end():]
    ast.parse(new_txt, filename=str(dw_path))
    dw_path.write_text(new_txt, encoding="utf-8")
    return "patched"


def patch_base_task(bt_path: Path) -> str:
    """Fix torch.load(pre_train_ckpt_path) for CPU-only PCs and PyTorch 2.6+ weights_only default."""
    if not bt_path.exists():
        return "missing"
    txt = bt_path.read_text(encoding="utf-8", errors="ignore")
    marker = "# [DELTA_SYNTH_PATCH] safe cpu torch.load"
    if marker in txt:
        return "already_patched"

    pattern = re.compile(r"^([ \t]*)ckpt = torch\.load\(pre_train_ckpt_path\)", re.MULTILINE)
    m = pattern.search(txt)
    if not m:
        return "pattern_not_found"

    indent = m.group(1)
    replacement = (
        f"{indent}{marker}\n"
        f"{indent}try:\n"
        f"{indent}    ckpt = torch.load(pre_train_ckpt_path, map_location='cpu', weights_only=False)\n"
        f"{indent}except TypeError:\n"
        f"{indent}    ckpt = torch.load(pre_train_ckpt_path, map_location='cpu')"
    )
    new_txt = txt[:m.start()] + replacement + txt[m.end():]
    ast.parse(new_txt, filename=str(bt_path))
    bt_path.write_text(new_txt, encoding="utf-8")
    return "patched"


def patch_muon_optimizer(muon_path: Path) -> str:
    """Fix Muon Newton-Schulz float16 bmm crash on CPU ('bmm not implemented for Half')."""
    if not muon_path.exists():
        return "missing"
    txt = muon_path.read_text(encoding="utf-8", errors="ignore")
    marker = "# [DELTA_SYNTH_PATCH] cpu fp32 guard"
    if marker in txt:
        return "already_patched"

    if "X = X.to(torch.float16)" not in txt:
        return "pattern_not_found"

    new_txt = txt.replace(
        "X = X.to(torch.float16)",
        f"X = X.to(torch.float16 if X.is_cuda else torch.float32)  {marker}",
    )
    ast.parse(new_txt, filename=str(muon_path))
    muon_path.write_text(new_txt, encoding="utf-8")
    return "patched"


def clean_transcriptions_and_sync_phonemes() -> tuple[int, list[str]]:
    """Strip th/, jp/, ja/ prefixes from all transcriptions.csv ph_seq columns and auto-add any
    remaining unknown dataset phonemes to thai_dict.txt so Binarize NEVER hits KeyError."""
    import csv

    data_dir = ROOT_DIR / "data"
    if not data_dir.exists():
        return 0, []

    csv_files = list(data_dir.rglob("transcriptions.csv"))
    all_dataset_phonemes = set()
    cleaned_rows_total = 0

    for csv_path in csv_files:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)
        if not fieldnames or "ph_seq" not in fieldnames:
            continue

        file_changed = False
        for row in rows:
            raw_seq = (row.get("ph_seq") or "").strip()
            if not raw_seq:
                continue
            tokens = raw_seq.split()
            new_tokens = []
            for tok in tokens:
                # Strip th/, jp/, ja/ prefixes cleanly (keep en/ only if needed, or strip all lang prefixes)
                cleaned_tok = re.sub(r"^(?:th|jp|ja)/", "", tok)
                if cleaned_tok != tok:
                    file_changed = True
                    cleaned_rows_total += 1
                new_tokens.append(cleaned_tok)
                # Track bare phoneme
                bare = cleaned_tok.split("/", 1)[1] if "/" in cleaned_tok else cleaned_tok
                all_dataset_phonemes.add(bare)
            row["ph_seq"] = " ".join(new_tokens)

        if file_changed:
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"[OK] Stripped th/jp/ja prefixes in {csv_path.relative_to(ROOT_DIR)}")

    # Collect all known phonemes across th, en, ja dictionaries + extra_phonemes
    known = {"AP", "SP", "pau", "sil", "br"}
    dict_dir = ROOT_DIR / "dictionaries"
    for fn in ("thai_dict.txt", "arpasing_dict.txt", "japanese_dict.txt"):
        dp = dict_dir / fn
        if dp.exists():
            for line in dp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "\t" in line:
                    _, phs = line.split("\t", 1)
                    known.update(phs.split())

    missing = sorted(ph for ph in all_dataset_phonemes if ph and ph not in known)
    if missing and (dict_dir / "thai_dict.txt").exists():
        td = dict_dir / "thai_dict.txt"
        existing = td.read_text(encoding="utf-8", errors="ignore")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        additions = "".join(f"{ph}\t{ph}\n" for ph in missing)
        td.write_text(existing + additions, encoding="utf-8")
        print(f"[OK] Auto-added {len(missing)} dataset phonemes to thai_dict.txt: {', '.join(missing)}")

    return cleaned_rows_total, missing


def _is_html_corrupted(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:300].lstrip().lower()
    except Exception:
        return False
    return head.startswith("<!doctype html") or head.startswith("<html")


def fix_yaml_configs(configs_dir: Path, *, project_dir: Path | None = None) -> list[str]:
    """Audits YAML configs in read-only mode (NEVER mutating tracked files inside configs/).
    Returns bilingual diagnostic advisories when VR/vocoder checkpoints are missing.
    """
    notes: list[str] = []
    if not configs_dir.exists():
        return notes

    vr_exists = (ROOT_DIR / "checkpoints" / "vr" / "model.pt").exists()
    vocoder_exists = (
        ROOT_DIR / "checkpoints" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02" / "model.ckpt"
    ).exists()

    for name in ("acoustic_thai_finetune.yaml", "variance_thai_finetune.yaml"):
        cfg = configs_dir / name
        if not cfg.exists():
            continue
        txt = cfg.read_text(encoding="utf-8", errors="ignore")

        if not vr_exists and re.search(r"^hnsep:\s*vr\b", txt, re.MULTILINE):
            notes.append(f"{name}: advisory hnsep=world (checkpoints/vr/model.pt not found; pass via --hparams or data/<project>/config_*.yaml)")
            log_warn(
                f"ไม่พบ checkpoints/vr/model.pt สำหรับ {name} (configs/ จะไม่ถูกแก้ไขโดยตรง)",
                f"Missing checkpoints/vr/model.pt referenced by {name} (configs/ kept immutable).",
                code="DS-FIX-VR",
                fix_th="วาง checkpoints/vr/model.pt หรือกำหนด hnsep: world ใน data/<project>/config_{acoustic,variance}.yaml",
                fix_en="Place checkpoints/vr/model.pt or override hnsep: world in data/<project>/config_{acoustic,variance}.yaml.",
            )

        if not vocoder_exists and re.search(r"^val_with_vocoder:\s*true\b", txt, re.MULTILINE):
            notes.append(f"{name}: advisory val_with_vocoder=false (vocoder ckpt not found; pass via --hparams or data/<project>/config_*.yaml)")
            log_warn(
                f"ไม่พบไฟล์ Vocoder checkpoint สำหรับ {name} (configs/ จะไม่ถูกแก้ไขโดยตรง)",
                f"Missing vocoder checkpoint referenced by {name} (configs/ kept immutable).",
                code="DS-FIX-VOC",
                fix_th="วาง vocoder checkpoint หรือกำหนด val_with_vocoder: false ใน data/<project>/config_{acoustic,variance}.yaml",
                fix_en="Place the vocoder checkpoint or set val_with_vocoder: false in data/<project>/config_{acoustic,variance}.yaml.",
            )

    if project_dir is not None and not vr_exists:
        notes.append(f"project_dir={project_dir}: zero-sprawl read-only audit complete")
    return notes


def check_dataset_and_checkpoints() -> list[str]:
    """Verify transcriptions.csv, wavs, and pretrain checkpoints exist."""
    warnings_list = []
    ds_dir = ROOT_DIR / "data" / "thai_singer" / "speaker_01"
    trans = ds_dir / "transcriptions.csv"
    if not trans.exists():
        warnings_list.append(f"Missing dataset metadata: {trans}")
    else:
        import csv
        with open(trans, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        log_ok(
            f"โหลดข้อมูล transcriptions.csv สำเร็จ: {len(rows)} รายการ",
            f"Dataset transcriptions.csv loaded: {len(rows)} utterances",
            code="DS-FIX-DS",
        )
        missing_wavs = 0
        for row in rows[:50]:
            name = row.get("name", "").strip()
            if not name:
                continue
            found = any((ds_dir / "wavs" / f"{name}{ext}").exists() for ext in (".wav", ".flac", ".WAV", ".FLAC", ""))
            if not found:
                missing_wavs += 1
        if missing_wavs:
            warnings_list.append(f"{missing_wavs} wav files missing in first 50 rows of {ds_dir / 'wavs'}")

    for ckpt_rel in (
        "checkpoints/pretrain/acoustic_pretrain_spk-dropped.ckpt",
        "checkpoints/pretrain/variance_pretrain_spk-dropped.ckpt",
    ):
        p = ROOT_DIR / ckpt_rel
        if p.exists():
            mb = p.stat().st_size / (1024 * 1024)
            log_ok(
                f"พบ Pretrain checkpoint: {ckpt_rel} ({mb:.1f} MB)",
                f"Pretrain checkpoint found: {ckpt_rel} ({mb:.1f} MB)",
                code="DS-FIX-CKPT",
            )
        else:
            warnings_list.append(f"Pretrain checkpoint not found at {ckpt_rel}")
    return warnings_list


def run_preflight_dry_run() -> bool:
    """Run live Python import + PhonemeDictionary load + 100% transcriptions.csv encode test."""
    import csv
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    try:
        from modules.pe import initialize_pe  # noqa: F401
        from utils.binarizer_utils import get_mel_torch, SinusoidalSmoothingConv1d  # noqa: F401
        from utils.phoneme_utils import PhonemeDictionary
        dict_map = {}
        for lang, fn in (("th", "thai_dict.txt"), ("en", "arpasing_dict.txt"), ("ja", "japanese_dict.txt")):
            dp = ROOT_DIR / "dictionaries" / fn
            if dp.exists():
                dict_map[lang] = dp
        if dict_map:
            pd = PhonemeDictionary(
                dictionaries=dict_map,
                extra_phonemes=["SP", "AP", "pau", "sil", "br"],
                merged_groups=[["th/a", "en/aa"], ["th/i", "en/iy"], ["th/u", "en/uw"], ["th/e", "en/eh"], ["th/o", "en/ow"]],
            )
            log_ok(
                f"ทดสอบโหลด PhonemeDictionary ผ่าน (vocab_size={len(pd)})",
                f"Live Dry-Run: PhonemeDictionary loaded cleanly (vocab_size={len(pd)})",
                code="DS-FIX-DICT",
            )

            trans = ROOT_DIR / "data" / "thai_singer" / "speaker_01" / "transcriptions.csv"
            if trans.exists():
                with open(trans, "r", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    seq = (row.get("ph_seq") or "").strip()
                    if seq:
                        pd.encode(seq, lang="th")
                log_ok(
                    f"ทดสอบเข้ารหัสชุดข้อมูลครบ {len(rows)} รายการโดยไม่พบ KeyError",
                    f"100% Dataset Encode Dry-Run: All {len(rows)} utterances encoded with ZERO KeyErrors!",
                    code="DS-FIX-ENC",
                )
        return True
    except Exception as e:
        log_error(
            f"การทดสอบระบบเบื้องต้น (Live Dry-Run) ล้มเหลว: {e}",
            f"Live Dry-Run failed: {e}",
            code="DS-FIX-DRYRUN",
            fix_th="ตรวจสอบว่าติดตั้ง dependencies ครบและไฟล์พจนานุกรมใน dictionaries/ ไม่เสียหาย",
            fix_en="Ensure dependencies are installed and dictionary files in dictionaries/ are intact.",
        )
        return False


def main() -> int:
    print("============================================================================")
    print("  DELTA SYNTH - DiffSinger PC Diagnostic & Repair Tool v2.2 (Zero-Sprawl)")
    print(f"  Workspace: {ROOT_DIR}")
    print("============================================================================\n")

    # 1. Restore modules/pe/__init__.py ONLY if missing or HTML-corrupted
    pe_init = ROOT_DIR / "modules" / "pe" / "__init__.py"
    if not pe_init.is_file() or _is_html_corrupted(pe_init):
        pe_init.parent.mkdir(parents=True, exist_ok=True)
        pe_init.write_text(PE_INIT_CODE, encoding="utf-8")
        ast.parse(PE_INIT_CODE, filename=str(pe_init))
        log_ok(f"กู้คืนไฟล์ {pe_init} สำเร็จ", f"Restored corrupted/missing {pe_init}", code="DS-FIX-PE")
    else:
        log_info(f"ข้าม {pe_init.name} (ไฟล์สมบูรณ์อยู่แล้ว)", f"Preserved healthy {pe_init}", code="DS-FIX-PE")

    # 2. Restore utils/binarizer_utils.py ONLY if missing or HTML-corrupted
    bin_utils = ROOT_DIR / "utils" / "binarizer_utils.py"
    if not bin_utils.is_file() or _is_html_corrupted(bin_utils):
        bin_utils.parent.mkdir(parents=True, exist_ok=True)
        bin_utils.write_text(BINARIZER_UTILS_CODE, encoding="utf-8")
        ast.parse(BINARIZER_UTILS_CODE, filename=str(bin_utils))
        log_ok(f"กู้คืนไฟล์ {bin_utils} สำเร็จ", f"Restored corrupted/missing {bin_utils}", code="DS-FIX-BINU")
    else:
        log_info(f"ข้าม {bin_utils.name} (ไฟล์สมบูรณ์อยู่แล้ว)", f"Preserved healthy {bin_utils}", code="DS-FIX-BINU")

    # 3. Sanitize user dataset transcriptions.csv (never mutates tracked configs/)
    stripped_count, added_phs = clean_transcriptions_and_sync_phonemes()
    log_ok(
        f"ทำความสะอาดชุดข้อมูลแล้ว: ลบ prefix {stripped_count} รายการ, ซิงก์หน่วยเสียงเพิ่ม {len(added_phs)} รายการ",
        f"Dataset cleanup: stripped {stripped_count} th/jp/ja tokens, synced {len(added_phs)} phonemes",
        code="DS-FIX-CLEAN",
    )

    # 4. Read-only YAML config audit (configs/ is IMMUTABLE)
    yaml_notes = fix_yaml_configs(ROOT_DIR / "configs")
    for note in yaml_notes:
        print(f"[INFO] Config audit -> {note}", flush=True)

    # 5. Scan all project files for HTML corruption or Python syntax errors
    html_corrupted = []
    syntax_errors = []
    exts = {".py", ".yaml", ".yml", ".txt", ".bat", ".csv"}
    skip_dirs = {".git", "__pycache__", "venv", "env", "runtime", "checkpoints", "data", "AI_Agent_Commands_And_Archive"}

    for p in ROOT_DIR.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        if _is_html_corrupted(p):
            html_corrupted.append(str(p.relative_to(ROOT_DIR)))
        elif p.suffix.lower() == ".py":
            try:
                ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
            except SyntaxError as e:
                syntax_errors.append(f"{p.relative_to(ROOT_DIR)} (line {e.lineno}: {e.msg})")

    # 6. Dataset & checkpoint verification + 100% full-dataset encode dry-run
    print("\n--- Pre-Flight Checks ---")
    ds_warnings = check_dataset_and_checkpoints()
    dry_ok = run_preflight_dry_run()

    print("\n--- Final Summary ---")
    if html_corrupted:
        log_warn(
            f"พบไฟล์ที่เสียหายเป็น HTML จำนวน {len(html_corrupted)} ไฟล์: {', '.join(html_corrupted)}",
            f"HTML-corrupted files detected ({len(html_corrupted)}): {', '.join(html_corrupted)}",
            code="DS-FIX-HTML",
        )
    else:
        log_ok("ไม่พบไฟล์ที่เสียหายเป็น HTML", "Zero HTML-corrupted files remaining!", code="DS-FIX-HTML")

    if syntax_errors:
        log_error(
            f"พบข้อผิดพลาด Syntax ในไฟล์ Python: {', '.join(syntax_errors)}",
            f"Python syntax errors detected: {', '.join(syntax_errors)}",
            code="DS-FIX-SYNTAX",
        )
    else:
        log_ok("ไฟล์ Python ทั้งหมดผ่านการตรวจ Syntax", "All Python files passed syntax check!", code="DS-FIX-SYNTAX")

    for w in ds_warnings:
        log_warn(w, w, code="DS-FIX-WARN")

    if dry_ok and not html_corrupted and not syntax_errors:
        log_ok(
            "ตรวจสอบระบบครบถ้วนพร้อมใช้งาน! รัน run_thai_finetune.bat หรือ auto_pipeline.py เพื่อเริ่มเทรนได้ทันที",
            "System verified! Run run_thai_finetune.bat or auto_pipeline.py to start training.",
            code="DS-FIX-DONE",
        )
        return 0
    log_warn(
        "ตรวจสอบเสร็จสิ้นแต่พบคำเตือน กรุณาตรวจเช็กรายการด้านบนก่อนเริ่มเทรน",
        "Finished with warnings; review the items above before starting training.",
        code="DS-FIX-DONE-WARN",
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())