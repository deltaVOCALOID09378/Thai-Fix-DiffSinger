# -*- coding: utf-8 -*-
# ==============================================================================
# File: __init__.py
# Location: DiffSinger/modules/pe/__init__.py
# Version: 2.4 (Unified RMVPE Hub -> assets/rmvpe/ + initialize_pe Compatibility)
# Date: 27/12/2569 BE (27 December 2026 CE)
# Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#          Original by OpenVPI / DiffSinger Project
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


def _resolve_unified_rmvpe_path(pe_ckpt: str) -> str:
    """Resolve RMVPE checkpoint with unified project-root assets/rmvpe/ hub."""
    if pe_ckpt and os.path.exists(pe_ckpt):
        return pe_ckpt
    repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
    project_root = repo_root.parent
    prefer_onnx = bool(pe_ckpt and str(pe_ckpt).lower().endswith('.onnx'))
    candidates = []
    if pe_ckpt:
        candidates.append(repo_root / pe_ckpt)
        candidates.append(project_root / pe_ckpt)
    if prefer_onnx:
        candidates.append(project_root / 'assets' / 'rmvpe' / 'rmvpe.onnx')
        candidates.append(project_root / 'assets' / 'rmvpe' / 'rmvpe.pt')
    else:
        candidates.append(project_root / 'assets' / 'rmvpe' / 'rmvpe.pt')
        candidates.append(repo_root / 'checkpoints' / 'rmvpe' / 'model.pt')
        candidates.append(project_root / 'assets' / 'rmvpe' / 'rmvpe.onnx')
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return ''


@lru_cache(maxsize=2)
def _get_pitch_extractor(pe: str, pe_ckpt: str, device: torch.device) -> BasePE:
    """Build and cache the pitch extractor for the given configuration."""
    if pe == 'parselmouth':
        return ParselmouthPE()
    elif pe == 'rmvpe':
        resolved = _resolve_unified_rmvpe_path(pe_ckpt)
        if not resolved:
            print(
                f"[TH] คำเตือน: ไม่พบโมเดล RMVPE ที่ '{pe_ckpt}' หรือ assets/rmvpe/ ระบบสลับไปใช้ Parselmouth อัตโนมัติ\n"
                f"[EN] Warning: RMVPE checkpoint '{pe_ckpt}' not found (checked assets/rmvpe/). Falling back to ParselmouthPE.",
                flush=True,
            )
            return ParselmouthPE()
        return RMVPE(resolved, device=device)
    elif pe in ('harvest', 'pyworld', 'world'):
        return HarvestPE()
    else:
        print(
            f"[TH] คำเตือน: ไม่รู้จักตัวสกัดระดับเสียง '{pe}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ\n"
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
    """Compatibility wrapper used by AcousticBinarizer, VarianceBinarizer, and inference."""
    if pe is None:
        pe = hparams.get('pe', 'parselmouth')
    if pe_ckpt is None:
        pe_ckpt = hparams.get('pe_ckpt', 'checkpoints/rmvpe/model.pt')
    return get_pitch_extractor(pe, pe_ckpt, device=device)
