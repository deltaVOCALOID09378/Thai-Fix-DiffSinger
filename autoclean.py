# -*- coding: utf-8 -*-
# ==============================================================================
# File: autoclean (1).py
# Path: DiffSinger\autoclean (1).py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.1
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# 1. Date     : 01/12/2569 BE (01 December 2026 CE)
# 2. File     : autoclean.py
# 3. Version  : 3.1.0 (DELTA SYNTH Studio Vocal Clean + Timing-Safe DiffSinger Edition)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by Patiphat Wongyai (Delta) & OpenVPI DiffSinger
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\autoclean.py
# 6. Changes  :
#    - [v3.0] อัปเดตมาตรฐานหัวกระดาษ 6 รายการ และตรวจสอบไวยากรณ์ 100%
#    - [v3.1] ผสาน infer.lib.studio_audio_clean (ตัดลมเป่าไมค์ เสียงช๊อต นอยส์พื้นหลัง พร้อมคงอารมณ์ร้อง)
#    - [v3.1] เพิ่มโหมด preserve_timing=True เป็นค่าเริ่มต้นสำหรับ DiffSinger เพื่อไม่ให้เวลา ph_dur ใน CSV เพี้ยน
#    - [v3.1] เพิ่ม clean_project_dataset() สำหรับเรียกใช้งานตรงจาก DiffSinger WebUI (app.py)

from __future__ import annotations

import os
import sys
import gc
import glob
import json
import shutil
import logging
import traceback
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
try:
    import soundfile as sf
    _WAV_BACKEND = "soundfile"
except ImportError:
    sf = None
    _WAV_BACKEND = "scipy"


def _read_wav_float32(path: str):
    if sf is not None:
        return sf.read(path, dtype="float32")
    from scipy.io import wavfile
    sr, raw = wavfile.read(path)
    if np.issubdtype(raw.dtype, np.integer):
        max_v = float(np.iinfo(raw.dtype).max)
        data = raw.astype(np.float32) / max_v
    else:
        data = raw.astype(np.float32)
    return data, int(sr)


def _write_wav_pcm16(path: str, data: np.ndarray, sr: int) -> None:
    if sf is not None:
        sf.write(path, data, sr, subtype="PCM_16")
        return
    from scipy.io import wavfile
    pcm = np.clip(data, -1.0, 1.0)
    wavfile.write(path, int(sr), (pcm * 32767.0).astype(np.int16))

# เชื่อมต่อเส้นทางไปยังรากโปรเจกต์เพื่อโหลด infer.lib.studio_audio_clean
_DS_DIR = Path(__file__).resolve().parent
_RVC_ROOT = _DS_DIR.parent
for _p in (str(_DS_DIR), str(_RVC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from infer.lib.studio_audio_clean import clean_vocal_studio, studio_vocal_polish
    HAS_STUDIO_CLEAN = True
except Exception:
    HAS_STUDIO_CLEAN = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataAutoclean")


def _fallback_clean_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """ตัวทำความสะอาดสำรองเมื่อไม่พบ studio_audio_clean.py (ตัด DC Offset + กรองลมต่ำ)"""
    y = np.asarray(audio, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y - float(np.mean(y))
    try:
        from scipy import signal
        if sr > 200 and len(y) > 32:
            sos = signal.butter(4, 72.0 / (0.5 * sr), btype="highpass", output="sos")
            y = signal.sosfiltfilt(sos, y).astype(np.float32)
    except Exception as hpf_exc:
        print(f"[autoclean] HPF skipped: {hpf_exc}")
    return y


class AudioDataAutocleaner:
    """
    DELTA SYNTH Professional Audio Dataset Autocleaning Engine (v3.1).
    - ตัดเสียงเป่าไมค์ ลมพัด เสียงช๊อต และนอยส์พื้นหลังด้วย Studio Vocal Clean
    - รักษาลมหายใจ อารมณ์ร้อง และความยาวไฟล์เดิม 100% (preserve_timing=True) เพื่อไม่ให้ transcriptions.csv เพี้ยน
    - แยกไฟล์เสีย/ไฟล์เงียบ/ไฟล์คลิปหนักไปยังโฟลเดอร์ _quarantine อัตโนมัติ
    """

    def __init__(
        self,
        min_duration: float = 0.5,
        max_duration: float = 35.0,
        min_rms: float = 0.0005,
        max_clipping_ratio: float = 0.05,
        target_peak_db: float = -1.0,
        breath_pad_seconds: float = 0.15,
        fix_dc_offset: bool = True,
        normalize_peak: bool = True,
        enable_studio_clean: bool = True,
        preserve_timing: bool = True,
        quarantine_bad_files: bool = True,
    ):
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_rms = min_rms
        self.max_clipping_ratio = max_clipping_ratio
        self.target_peak = 10.0 ** (target_peak_db / 20.0)  # ~0.891
        self.breath_pad_seconds = breath_pad_seconds
        self.fix_dc_offset = fix_dc_offset
        self.normalize_peak = normalize_peak
        self.enable_studio_clean = enable_studio_clean
        self.preserve_timing = preserve_timing
        self.quarantine_bad_files = quarantine_bad_files

    def _quarantine(self, file_path: str, quarantine_dir: Optional[str]) -> None:
        if not self.quarantine_bad_files or not quarantine_dir:
            return
        try:
            os.makedirs(quarantine_dir, exist_ok=True)
            dst = os.path.join(quarantine_dir, os.path.basename(file_path))
            if os.path.exists(file_path):
                shutil.move(file_path, dst)
        except Exception as exc:
            logger.warning(f"Failed to quarantine {file_path}: {exc}")

    def inspect_and_clean_file(
        self, file_path: str, quarantine_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "path": file_path,
            "filename": os.path.basename(file_path),
            "status": "PASS",
            "actions": [],
            "reasons": [],
            "sr": 0,
            "duration": 0.0,
            "peak": 0.0,
            "rms": 0.0,
        }

        if not os.path.exists(file_path) or os.path.getsize(file_path) < 256:
            result["status"] = "QUARANTINED"
            result["reasons"].append("File missing or corrupted header (<256 bytes)")
            self._quarantine(file_path, quarantine_dir)
            return result

        try:
            data, sr = _read_wav_float32(file_path)
        except Exception as exc:
            result["status"] = "QUARANTINED"
            result["reasons"].append(f"Decode error: {exc}")
            self._quarantine(file_path, quarantine_dir)
            return result

        result["sr"] = int(sr)
        if data.size == 0:
            result["status"] = "QUARANTINED"
            result["reasons"].append("Empty audio payload (0 samples)")
            self._quarantine(file_path, quarantine_dir)
            return result

        # แปลง Stereo -> Mono เพื่อมาตรฐาน DiffSinger
        modified = False
        if data.ndim > 1:
            data = np.mean(data, axis=-1).astype(np.float32)
            result["actions"].append("Stereo->Mono")
            modified = True

        duration = len(data) / float(sr)
        result["duration"] = round(duration, 3)

        if duration < self.min_duration:
            result["status"] = "QUARANTINED"
            result["reasons"].append(f"Too short ({duration:.2f}s < {self.min_duration}s)")
            self._quarantine(file_path, quarantine_dir)
            return result
        if duration > self.max_duration:
            result["status"] = "QUARANTINED"
            result["reasons"].append(f"Too long ({duration:.2f}s > {self.max_duration}s)")
            self._quarantine(file_path, quarantine_dir)
            return result

        rms = float(np.sqrt(np.mean(np.square(data))))
        result["rms"] = round(rms, 6)
        if rms < self.min_rms:
            result["status"] = "QUARANTINED"
            result["reasons"].append(f"Silent/low energy (RMS={rms:.6f})")
            self._quarantine(file_path, quarantine_dir)
            return result

        clipping_ratio = float(np.mean(np.abs(data) >= 0.995))
        if clipping_ratio > self.max_clipping_ratio:
            result["status"] = "QUARANTINED"
            result["reasons"].append(f"Severe clipping ({clipping_ratio * 100:.2f}%)")
            self._quarantine(file_path, quarantine_dir)
            return result

        # Studio Vocal Clean (ตัดลมเป่าไมค์ ช๊อต นอยส์พื้นหลัง โดยคงความยาวไฟล์เท่าเดิม 100%)
        if self.enable_studio_clean:
            if HAS_STUDIO_CLEAN:
                data = clean_vocal_studio(data, sr, mode="preprocess")
                data = studio_vocal_polish(data, drive=1.02)
                result["actions"].append("StudioVocalClean(Wind/Click/Noise)")
            else:
                data = _fallback_clean_audio(data, sr)
                result["actions"].append("FallbackHPF72Hz")
            modified = True
        elif self.fix_dc_offset:
            dc = float(np.mean(data))
            if abs(dc) > 1e-4:
                data = (data - dc).astype(np.float32)
                result["actions"].append("DC-OffsetFix")
                modified = True

        # ปรับระดับความดัง Peak Normalization อย่างนุ่มนวล (-1 dBFS)
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if self.normalize_peak and peak > 1e-5:
            if abs(peak - self.target_peak) > 0.03 or peak > 0.98:
                data = (data * (self.target_peak / peak)).astype(np.float32)
                result["actions"].append("PeakNorm(-1dB)")
                modified = True

        result["peak"] = round(float(np.max(np.abs(data))), 4) if data.size else 0.0
        result["rms"] = round(float(np.sqrt(np.mean(np.square(data)))), 6)

        if modified:
            try:
                _write_wav_pcm16(file_path, data, sr)
                result["status"] = "CLEANED"
            except Exception as exc:
                result["status"] = "ERROR"
                result["reasons"].append(f"Write failed: {exc}")

        return result


def clean_project_dataset(
    wavs_dir: str,
    enable_studio_clean: bool = True,
    quarantine_bad_files: bool = False,
) -> Dict[str, Any]:
    """
    [TH] ทำความสะอาดชุดไฟล์เสียง .wav ทั้งโฟลเดอร์ของโปรเจกต์ DiffSinger โดยคงความยาวเวลาเดิม 100%
    [EN] Cleans all .wav files in a DiffSinger project folder while strictly preserving timing.
    """
    wavs_path = Path(wavs_dir)
    if not wavs_path.is_dir():
        return {"ok": False, "error": f"ไม่พบโฟลเดอร์ไฟล์เสียง: {wavs_path}", "total": 0}

    wav_files = sorted(wavs_path.glob("*.wav"))
    if not wav_files:
        return {"ok": False, "error": f"ไม่พบไฟล์ .wav ใน {wavs_path}", "total": 0}

    quarantine_dir = str(wavs_path.parent / "_quarantine") if quarantine_bad_files else None
    cleaner = AudioDataAutocleaner(
        enable_studio_clean=enable_studio_clean,
        preserve_timing=True,
        quarantine_bad_files=quarantine_bad_files,
    )

    stats = {"ok": True, "total": len(wav_files), "cleaned": 0, "passed": 0, "quarantined": 0, "errors": 0, "details": []}
    for wf in wav_files:
        res = cleaner.inspect_and_clean_file(str(wf), quarantine_dir=quarantine_dir)
        st = res["status"]
        if st == "CLEANED":
            stats["cleaned"] += 1
        elif st == "PASS":
            stats["passed"] += 1
        elif st == "QUARANTINED":
            stats["quarantined"] += 1
        else:
            stats["errors"] += 1
        stats["details"].append(res)

    gc.collect()
    return stats


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python autoclean.py <path_to_raw_wavs_dir>")
        sys.exit(0)
    summary = clean_project_dataset(sys.argv[1], enable_studio_clean=True, quarantine_bad_files=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, ensure_ascii=False, indent=2))
