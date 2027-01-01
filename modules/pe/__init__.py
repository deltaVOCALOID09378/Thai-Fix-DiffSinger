# -*- coding: utf-8 -*-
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
from utils.bilingual_logger import log_warn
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
            alt_ckpt = repo_root / (pe_ckpt or 'checkpoints/rmvpe/model.pt')
            if alt_ckpt.exists():
                pe_ckpt = str(alt_ckpt)
            else:
                log_warn(
                    f"ไม่พบโมเดล RMVPE ที่ '{pe_ckpt}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ",
                    f"RMVPE checkpoint '{pe_ckpt}' not found. Falling back to ParselmouthPE.",
                    code="DS-BIN-003",
                    fix_th="วางไฟล์ checkpoints/rmvpe/model.pt หรือกำหนด pe_ckpt ใน config หากต้องการใช้ RMVPE",
                    fix_en="Place checkpoints/rmvpe/model.pt or set pe_ckpt in config if you want RMVPE.",
                )
                return ParselmouthPE()
        return RMVPE(pe_ckpt, device=device)
    elif pe in ('harvest', 'pyworld', 'world'):
        return HarvestPE()
    else:
        log_warn(
            f"ไม่รู้จักตัวสกัดระดับเสียง '{pe}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ",
            f"Unknown pitch extractor '{pe}'. Falling back to ParselmouthPE.",
            code="DS-BIN-004",
            fix_th="ตั้งค่า pe เป็น 'rmvpe', 'parselmouth' หรือ 'harvest' ในไฟล์ config",
            fix_en="Set pe to 'rmvpe', 'parselmouth', or 'harvest' in your config.",
        )
        return ParselmouthPE()


def clear_pe_cache() -> None:
    """Clear cached pitch extractor instances to release GPU/RAM memory."""
    _get_pitch_extractor.cache_clear()
    if hasattr(initialize_pe, 'cache_clear'):
        initialize_pe.cache_clear()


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
