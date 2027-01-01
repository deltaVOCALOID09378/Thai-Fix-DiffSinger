# -*- coding: utf-8 -*-
# ==============================================================================
# File: binarizer_utils.py
# Location: DiffSinger/utils/binarizer_utils.py
# Version: 2.1 (Restored & Hardened for Thai-Fix-DiffSinger)
# Date: 23/12/2569 BE (23 December 2026 CE)
# Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#          Original by OpenVPI / DiffSinger Project
# ==============================================================================
import threading
from typing import Union

import librosa
import numpy as np
import parselmouth
import torch

from modules.nsf_hifigan.nvSTFT import STFT
from utils.decomposed_waveform import DecomposedWaveform
from utils.pitch_utils import interp_f0

_STFT_CACHE = {}
_STFT_CACHE_LOCK = threading.Lock()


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
    with _STFT_CACHE_LOCK:
        stft = _STFT_CACHE.get(cache_key)
        if stft is None:
            stft = STFT(
                samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device=device
            )
            _STFT_CACHE[cache_key] = stft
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


def dur_sec_to_frames(dur_sec, timestep: float, device='cpu'):
    """Convert duration sequence in seconds (1D or 2D numpy/tensor) to frame counts."""
    if isinstance(dur_sec, np.ndarray):
        dur_sec = torch.from_numpy(dur_sec).to(device=device, dtype=torch.float32)
    elif not isinstance(dur_sec, torch.Tensor):
        dur_sec = torch.as_tensor(dur_sec, dtype=torch.float32, device=device)
    else:
        dur_sec = dur_sec.to(device=device, dtype=torch.float32)
    acc = torch.round(torch.cumsum(dur_sec, dim=-1) / timestep + 0.5).long()
    zero = torch.zeros((*acc.shape[:-1], 1), dtype=torch.long, device=acc.device)
    return torch.diff(acc, dim=-1, prepend=zero)
