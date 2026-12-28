# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date      : 23/12/2569 BE (23 December 2026 CE)
# 2. File      : variance_binarizer.py
# 3. Version   : 2.2 (Full Variance Extraction + Multilingual Prefix Safe + Empty-WAV Guard)
# 4. Credits   : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                Original by OpenVPI / DiffSinger Project
# 5. Location  : DiffSinger/preprocessing/variance_binarizer.py
# 6. Changes   :
#    - Restored full extraction of energy, breathiness, voicing, and tension
#      (fixes KeyError: 'energy' in training/variance_task.py:75).
#    - Preserved multilingual phoneme prefixes (th/, en/, ja/) without stripping '/'.
#    - Added empty/0-sample waveform guard before RMVPE pitch extraction
#      (prevents RuntimeError: cannot reshape tensor of 0 elements into shape [-1, 0]).
#    - Restored full predict_dur (ph2word, midi) and predict_pitch (note_midi,
#      note_rest, note_dur, mel2note, base_pitch) with auto-estimation fallback.
#    - Aligned length = int(ph_acc[-1]) for exact frame consistency.
# ==============================================================================
import csv
import gc
import json
import os
import re
import pathlib

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import interpolate

from basics.base_binarizer import BaseBinarizer, BinarizationError
from basics.base_pe import BasePE
from modules.fastspeech.tts_modules import LengthRegulator
from modules.pe import initialize_pe
from utils.bilingual_logger import log_exception, log_info, log_warn
from utils.binarizer_utils import (
    SinusoidalSmoothingConv1d,
    get_breathiness,
    get_energy_librosa,
    get_mel2ph_torch,
    get_tension_base_harmonic,
    get_voicing,
)
from utils.decomposed_waveform import DecomposedWaveform
from utils.hparams import hparams
from utils.infer_utils import resample_align_curve
from utils.pitch_utils import interp_f0
from utils.plot import distribution_to_figure

os.environ["OMP_NUM_THREADS"] = "1"
VARIANCE_ITEM_ATTRIBUTES = [
    'spk_id',
    'languages',
    'tokens',
    'ph_dur',
    'midi',
    'ph2word',
    'mel2ph',
    'note_midi',
    'note_rest',
    'note_dur',
    'note_glide',
    'mel2note',
    'base_pitch',
    'pitch',
    'uv',
    'energy',
    'breathiness',
    'voicing',
    'tension',
]
WAV_CANDIDATE_EXTENSIONS = ['.wav', '.flac']
DS_INDEX_SEP = '#'

pitch_extractor: BasePE = None
midi_smooth: SinusoidalSmoothingConv1d = None
energy_smooth: SinusoidalSmoothingConv1d = None
breathiness_smooth: SinusoidalSmoothingConv1d = None
voicing_smooth: SinusoidalSmoothingConv1d = None
tension_smooth: SinusoidalSmoothingConv1d = None


def reset_worker_globals() -> None:
    """Reset module-level pitch extractor and smoother caches."""
    global pitch_extractor, midi_smooth, energy_smooth, breathiness_smooth, voicing_smooth, tension_smooth
    pitch_extractor = None
    midi_smooth = None
    energy_smooth = None
    breathiness_smooth = None
    voicing_smooth = None
    tension_smooth = None


def log_bilingual(th, en):
    """แสดงผลข้อความ 2 ภาษาตามมาตรฐานของ DELTA SYNTH"""
    return log_info(th, en)


def _resolve_hnsep_algorithm() -> str:
    alg = hparams.get('hnsep', 'world')
    if alg == 'vr':
        ckpt = hparams.get('hnsep_ckpt', 'checkpoints/vr/model.pt')
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        if not (ckpt and (os.path.exists(ckpt) or (repo_root / ckpt).exists())):
            return 'world'
    return alg


def _auto_estimate_ph_num(ph_tokens: list) -> list:
    """
    Estimate word/syllable phoneme counts (ph_num) when transcriptions.csv
    does not contain a 'ph_num' column, guaranteeing sum(ph_num) == len(ph_tokens).
    """
    if not ph_tokens:
        return []
    return [1] * len(ph_tokens)


def _infer_utterance_lang(item_name: str, default_lang: str, lang_map: dict) -> str:
    """ตรวจจับภาษาของแต่ละไฟล์เสียงจากชื่อไฟล์ (TH / EN / JP) เพื่อรองรับชุดข้อมูล 3 ภาษาในโฟลเดอร์เดียว"""
    prefix = re.split(r'[_\-\s0-9]', str(item_name).strip(), maxsplit=1)[0].lower()
    alias = {'en': 'en', 'eng': 'en', 'jp': 'ja', 'ja': 'ja', 'jpn': 'ja', 'th': 'th', 'tha': 'th'}
    cand = alias.get(prefix)
    if cand and cand in lang_map:
        return cand
    return default_lang


class VarianceBinarizer(BaseBinarizer):
    def __init__(self):
        super().__init__(data_attrs=VARIANCE_ITEM_ATTRIBUTES)

        self.use_glide_embed = hparams.get('use_glide_embed', False)
        glide_types = hparams.get('glide_types', ['up', 'down'])
        if 'none' in glide_types:
            raise ValueError("| [ERROR] Type name 'none' is reserved and should not appear in glide_types.")
        self.glide_map = {
            'none': 0,
            **{
                typename: idx + 1
                for idx, typename in enumerate(glide_types)
            }
        }

        self.predict_energy = hparams.get('predict_energy', False)
        self.predict_breathiness = hparams.get('predict_breathiness', False)
        self.predict_voicing = hparams.get('predict_voicing', False)
        self.predict_tension = hparams.get('predict_tension', False)
        self.predict_variances = (
            self.predict_energy or self.predict_breathiness or self.predict_voicing or self.predict_tension
        )
        self.lr = LengthRegulator().to(self.device)
        self.prefer_ds = self.binarization_args.get('prefer_ds', False)
        self.cached_ds = {}
        self._processed_count = 0

        log_bilingual(
            f"VarianceBinarizer เริ่มต้นสำเร็จ: Predict Dur={hparams.get('predict_dur', False)}, "
            f"Predict Pitch={hparams.get('predict_pitch', False)}, "
            f"Predict Variances={self.predict_variances} "
            f"(E={self.predict_energy}, B={self.predict_breathiness}, V={self.predict_voicing}, T={self.predict_tension})",
            f"VarianceBinarizer Initialized: Predict Dur={hparams.get('predict_dur', False)}, "
            f"Predict Pitch={hparams.get('predict_pitch', False)}, "
            f"Predict Variances={self.predict_variances} "
            f"(E={self.predict_energy}, B={self.predict_breathiness}, V={self.predict_voicing}, T={self.predict_tension})"
        )

    def load_attr_from_ds(self, ds_id, name, attr, idx=0):
        item_name = f'{ds_id}:{name}'
        item_name_with_idx = f'{item_name}{DS_INDEX_SEP}{idx}'
        if item_name_with_idx in self.cached_ds:
            ds = self.cached_ds[item_name_with_idx][0]
        elif item_name in self.cached_ds:
            ds = self.cached_ds[item_name][idx]
        else:
            ds_path = self.raw_data_dirs[ds_id] / 'ds' / f'{name}{DS_INDEX_SEP}{idx}.ds'
            if ds_path.exists():
                cache_key = item_name_with_idx
            else:
                ds_path = self.raw_data_dirs[ds_id] / 'ds' / f'{name}.ds'
                cache_key = item_name
            if not ds_path.exists():
                return None
            with open(ds_path, 'r', encoding='utf-8-sig') as f:
                ds = json.load(f)
            if not isinstance(ds, list):
                ds = [ds]
            self.cached_ds[cache_key] = ds
            ds = ds[0] if cache_key == item_name_with_idx else ds[idx]
        return ds.get(attr)

    def load_meta_data(self, raw_data_dir: pathlib.Path, ds_id, spk, lang):
        meta_data_dict = {}
        trans_file = raw_data_dir / 'transcriptions.csv'
        log_bilingual(f"โหลดข้อมูลกำกับสำหรับ Variance: {trans_file}", f"Loading Variance metadata: {trans_file}")

        auto_ph_num_logged = False
        auto_note_logged = False

        with open(trans_file, 'r', encoding='utf-8-sig') as f:
            for utterance_label in csv.DictReader(f):
                utterance_label: dict
                item_name = (utterance_label.get('name') or '').strip()
                if not item_name:
                    continue
                item_base_name, *item_seg_idx = item_name.rsplit(DS_INDEX_SEP, maxsplit=1)
                item_idx = int(item_seg_idx[0]) if item_seg_idx else 0

                def require(attr, optional=False):
                    value = None
                    if self.prefer_ds:
                        value = self.load_attr_from_ds(ds_id, item_base_name, attr, item_idx)
                    if value is None:
                        value = utterance_label.get(attr)
                    if value is None and not self.prefer_ds:
                        value = self.load_attr_from_ds(ds_id, item_base_name, attr, item_idx)
                    if (value is None or str(value).strip() == '') and not optional:
                        raise ValueError(f"Missing required attribute '{attr}' of item '{item_name}'.")
                    return value

                wav_fn = None
                for ext in WAV_CANDIDATE_EXTENSIONS:
                    candidate_fn = raw_data_dir / 'wavs' / f'{item_name}{ext}'
                    if candidate_fn.exists():
                        wav_fn = candidate_fn
                        break
                    candidate_direct = raw_data_dir / f'{item_name}{ext}'
                    if candidate_direct.exists():
                        wav_fn = candidate_direct
                        break
                if wav_fn is None and not self.prefer_ds:
                    log_bilingual(
                        f"ข้าม '{item_name}': ไม่พบไฟล์เสียงใน {raw_data_dir / 'wavs'}",
                        f"Skipping '{item_name}': Waveform file not found."
                    )
                    continue

                # รักษา prefix ภาษา (เช่น th/a, en/aa) ไว้ครบถ้วน ห้าม replace('/')
                raw_ph_seq = str(require('ph_seq')).strip()
                raw_ph_dur = str(require('ph_dur')).strip()
                ph_tokens = raw_ph_seq.split()
                ph_durs = [float(x) for x in raw_ph_dur.split()]
                utt_lang = _infer_utterance_lang(item_name, lang, self.lang_map)

                temp_dict = {
                    'ds_idx': item_idx,
                    'spk_id': self.spk_map[spk],
                    'spk_name': spk,
                    'language_id': self.lang_map[utt_lang],
                    'language_name': utt_lang,
                    'wav_fn': str(wav_fn) if wav_fn is not None else None,
                    'lang_seq': [
                        (
                            self.lang_map[utt_lang if '/' not in p else p.split('/', maxsplit=1)[0]]
                            if self.phoneme_dictionary.is_cross_lingual(p if '/' in p else f'{utt_lang}/{p}')
                            else 0
                        )
                        for p in ph_tokens
                    ],
                    'ph_seq': self.phoneme_dictionary.encode(raw_ph_seq, lang=utt_lang),
                    'ph_dur': ph_durs,
                    'ph_text': raw_ph_seq,
                    'ph_tokens_raw': ph_tokens,
                }

                assert len(temp_dict['ph_seq']) == len(temp_dict['ph_dur']), \
                    f"Lengths of ph_seq and ph_dur mismatch in '{item_name}'."
                assert all(ph_dur >= 0 for ph_dur in temp_dict['ph_dur']), \
                    f"Negative ph_dur found in '{item_name}'."

                if hparams.get('predict_dur', False):
                    raw_ph_num = require('ph_num', optional=True)
                    if raw_ph_num is not None and str(raw_ph_num).strip() != '':
                        ph_num_list = [int(x) for x in str(raw_ph_num).split()]
                        if sum(ph_num_list) != len(temp_dict['ph_seq']):
                            ph_num_list = _auto_estimate_ph_num(ph_tokens)
                    else:
                        if not auto_ph_num_logged:
                            log_bilingual(
                                "ไม่พบคอลัมน์ 'ph_num' ใน CSV ระบบจะคำนวณการแบ่งคำ (ph_num) จากโฟนีมให้อัตโนมัติ",
                                "Column 'ph_num' not found in CSV; automatically deriving ph_num from ph_seq."
                            )
                            auto_ph_num_logged = True
                        ph_num_list = _auto_estimate_ph_num(ph_tokens)
                    temp_dict['ph_num'] = ph_num_list

                if hparams.get('predict_pitch', False):
                    raw_note_seq = require('note_seq', optional=True)
                    raw_note_dur = require('note_dur', optional=True)
                    if (
                        raw_note_seq is not None and str(raw_note_seq).strip() != ''
                        and raw_note_dur is not None and str(raw_note_dur).strip() != ''
                    ):
                        note_seq_list = str(raw_note_seq).split()
                        note_dur_list = [float(x) for x in str(raw_note_dur).split()]
                        if len(note_seq_list) == len(note_dur_list) and any(n != 'rest' for n in note_seq_list):
                            temp_dict['note_seq'] = note_seq_list
                            temp_dict['note_dur'] = note_dur_list
                            temp_dict['_auto_note_from_f0'] = False
                        else:
                            temp_dict['_auto_note_from_f0'] = True
                            temp_dict['note_seq'] = ['C4']
                            temp_dict['note_dur'] = [sum(ph_durs)]
                    else:
                        if not auto_note_logged:
                            log_bilingual(
                                "ไม่พบคอลัมน์ 'note_seq'/'note_dur' ใน CSV ระบบจะสกัดโน้ต MIDI อัตโนมัติจากความถี่เสียง (F0)",
                                "Columns 'note_seq'/'note_dur' not found in CSV; automatically extracting MIDI notes from audio F0."
                            )
                            auto_note_logged = True
                        temp_dict['_auto_note_from_f0'] = True
                        temp_dict['note_seq'] = ['C4']
                        temp_dict['note_dur'] = [sum(ph_durs)]

                    if hparams.get('use_glide_embed', False):
                        note_glide = require('note_glide', optional=True)
                        if note_glide is None or str(note_glide).strip() == '':
                            note_glide = ['none' for _ in temp_dict['note_seq']]
                        else:
                            note_glide = str(note_glide).split()
                            if len(note_glide) != len(temp_dict['note_seq']):
                                note_glide = ['none' for _ in temp_dict['note_seq']]
                        temp_dict['note_glide'] = note_glide

                meta_data_dict[f'{ds_id}:{item_name}'] = temp_dict

        log_bilingual(
            f"โหลดข้อมูลกำกับ Variance สำเร็จ: รวม {len(meta_data_dict)} รายการ",
            f"Variance metadata loaded successfully: Total {len(meta_data_dict)} items."
        )
        return meta_data_dict

    def check_coverage(self):
        super().check_coverage()
        if not hparams.get('predict_pitch', False):
            return

        midi_map = {}
        for item_name in self.items:
            for midi in self.items[item_name].get('note_seq', []):
                if midi == 'rest':
                    continue
                try:
                    m = librosa.note_to_midi(midi, round_midi=True)
                    midi_map[m] = midi_map.get(m, 0) + 1
                except Exception:
                    continue

        if midi_map:
            midis = sorted(midi_map.keys())
            notes = [librosa.midi_to_note(m, unicode=False) for m in range(midis[0], midis[-1] + 1)]
            fig = distribution_to_figure(
                title='MIDI Pitch Distribution Summary',
                x_label='MIDI Key', y_label='Number of occurrences',
                items=notes, values=[midi_map.get(m, 0) for m in range(midis[0], midis[-1] + 1)]
            )
            filename = self.binary_data_dir / 'midi_distribution.jpg'
            try:
                fig.savefig(fname=filename, bbox_inches='tight', pad_inches=0.25)
            finally:
                plt.close(fig)
            print(f"| save summary to '{filename}'")

    @torch.no_grad()
    def process_item(self, item_name, meta_data, binarization_args):
        try:
            ds_id, name = item_name.split(':', maxsplit=1)
            name = name.rsplit(DS_INDEX_SEP, maxsplit=1)[0]
            ds_id = int(ds_id)
            ds_seg_idx = meta_data['ds_idx']
            seconds = sum(meta_data['ph_dur'])
            T_ph = len(meta_data['ph_seq'])

            ph_dur_sec = torch.FloatTensor(meta_data['ph_dur']).to(self.device)
            ph_acc = torch.round(torch.cumsum(ph_dur_sec, dim=0) / self.timestep + 0.5).long()
            ph_dur = torch.diff(ph_acc, dim=0, prepend=torch.LongTensor([0]).to(self.device))
            length = max(1, int(ph_acc[-1]))

            processed_input = {
                'name': item_name,
                'wav_fn': meta_data['wav_fn'],
                'spk_id': meta_data['spk_id'],
                'spk_name': meta_data['spk_name'],
                'seconds': seconds,
                'length': length,
                'languages': np.array(meta_data['lang_seq'], dtype=np.int64),
                'tokens': np.array(meta_data['ph_seq'], dtype=np.int64),
                'ph_dur': ph_dur.cpu().numpy(),
                'ph_text': meta_data['ph_text'],
            }

            mel2ph = get_mel2ph_torch(
                self.lr, ph_dur_sec, length, self.timestep, device=self.device
            )

            if hparams.get('predict_pitch', False) or self.predict_variances:
                processed_input['mel2ph'] = mel2ph.cpu().numpy()

            waveform = None
            if meta_data['wav_fn'] is not None:
                waveform, _ = librosa.load(meta_data['wav_fn'], sr=hparams['audio_sample_rate'], mono=True)
                min_samples = max(int(hparams['hop_size']), 512)
                if waveform is None or len(waveform) < min_samples:
                    log_warn(
                        f"ข้ามไฟล์ '{item_name}': ไฟล์เสียงว่างเปล่าหรือสั้นเกินไป ({0 if waveform is None else len(waveform)} samples)",
                        f"Skipped '{item_name}': empty or too-short waveform ({0 if waveform is None else len(waveform)} samples)",
                        code="DS-BIN-007",
                    )
                    return None

            global pitch_extractor
            if pitch_extractor is None:
                pitch_extractor = initialize_pe()
            f0 = uv = None
            if self.prefer_ds:
                f0_seq = self.load_attr_from_ds(ds_id, name, 'f0_seq', idx=ds_seg_idx)
                if f0_seq is not None:
                    f0 = resample_align_curve(
                        np.array(f0_seq.split(), np.float32),
                        original_timestep=float(self.load_attr_from_ds(ds_id, name, 'f0_timestep', idx=ds_seg_idx)),
                        target_timestep=self.timestep,
                        align_length=length
                    )
                    uv = f0 == 0
                    f0, _ = interp_f0(f0, uv)
            if f0 is None and waveform is not None:
                f0, uv = pitch_extractor.get_pitch(
                    waveform, samplerate=hparams['audio_sample_rate'], length=length,
                    hop_size=hparams['hop_size'], f0_min=hparams['f0_min'], f0_max=hparams['f0_max'],
                    interp_uv=True
                )
            if f0 is None or uv is None:
                log_warn(
                    f"ข้ามไฟล์ '{item_name}': ไม่สามารถสกัดค่า F0 ได้",
                    f"Skipped '{item_name}': failed to extract f0",
                    code="DS-BIN-007",
                )
                return None

            uv_arr = np.asarray(uv, dtype=bool)
            if uv_arr.all():
                log_warn(
                    f"ข้ามไฟล์ '{item_name}': ไม่พบค่า F0 (เสียงเงียบทั้งหมด)",
                    f"Skipped '{item_name}': empty ground truth f0",
                    code="DS-BIN-007",
                )
                return None

            pitch = torch.from_numpy(
                librosa.hz_to_midi(np.clip(f0.astype(np.float32), a_min=1e-5, a_max=None)).astype(np.float32)
            ).to(self.device)

            mel2dur = torch.gather(F.pad(ph_dur, [1, 0], value=1), 0, mel2ph).clamp(min=1)
            ph_midi = pitch.new_zeros(T_ph + 1).scatter_add(
                0, mel2ph, pitch / mel2dur
            )[1:]
            ph_midi_rounded = ph_midi.round().long().clamp(min=0, max=127).cpu().numpy()

            if hparams.get('predict_dur', False):
                ph_num = torch.LongTensor(meta_data['ph_num']).to(self.device)
                ph2word = self.lr(ph_num[None])[0]
                processed_input['ph2word'] = ph2word.cpu().numpy()
                processed_input['midi'] = ph_midi_rounded

            if hparams.get('predict_pitch', False):
                if meta_data.get('_auto_note_from_f0', False):
                    raw_tokens = meta_data.get('ph_tokens_raw', [])
                    auto_note_seq = []
                    auto_note_dur = []
                    mel2ph_np = mel2ph.cpu().numpy()
                    for idx_ph in range(T_ph):
                        p_tok = raw_tokens[idx_ph] if idx_ph < len(raw_tokens) else ''
                        dur_val = float(meta_data['ph_dur'][idx_ph])
                        ph_frames = (mel2ph_np == (idx_ph + 1))
                        is_unvoiced = (p_tok in ('SP', 'AP', 'sil', 'pau', 'br')) or (
                            ph_frames.any() and uv_arr[ph_frames].mean() > 0.85
                        )
                        if is_unvoiced:
                            note_label = 'rest'
                        else:
                            m_val = int(np.clip(ph_midi_rounded[idx_ph], 36, 96))
                            note_label = librosa.midi_to_note(m_val, unicode=False)
                        auto_note_seq.append(note_label)
                        auto_note_dur.append(dur_val)
                    if all(n == 'rest' for n in auto_note_seq):
                        median_m = int(np.clip(np.median(ph_midi_rounded), 36, 96))
                        auto_note_seq[0] = librosa.midi_to_note(median_m, unicode=False)
                    note_seq_use = auto_note_seq
                    note_dur_use = auto_note_dur
                else:
                    note_seq_use = meta_data['note_seq']
                    note_dur_use = meta_data['note_dur']

                note_midi = np.array(
                    [(librosa.note_to_midi(n, round_midi=False) if n != 'rest' else -1) for n in note_seq_use],
                    dtype=np.float32
                )
                note_rest = note_midi < 0
                if note_rest.all():
                    note_midi[:] = float(np.median(ph_midi_rounded))
                    note_rest[:] = False
                elif note_rest.any():
                    valid_idx = np.where(~note_rest)[0]
                    if len(valid_idx) == 1:
                        note_midi[note_rest] = note_midi[valid_idx[0]]
                    else:
                        interp_func = interpolate.interp1d(
                            valid_idx, note_midi[~note_rest],
                            kind='nearest', fill_value='extrapolate'
                        )
                        note_midi[note_rest] = interp_func(np.where(note_rest)[0])
                processed_input['note_midi'] = note_midi
                processed_input['note_rest'] = note_rest
                note_midi_t = torch.from_numpy(note_midi).to(self.device)

                note_dur_sec = torch.FloatTensor(note_dur_use).to(self.device)
                note_acc = torch.round(torch.cumsum(note_dur_sec, dim=0) / self.timestep + 0.5).long()
                note_dur = torch.diff(note_acc, dim=0, prepend=torch.LongTensor([0]).to(self.device))
                processed_input['note_dur'] = note_dur.cpu().numpy()

                mel2note = get_mel2ph_torch(
                    self.lr, note_dur_sec, mel2ph.shape[0], self.timestep, device=self.device
                )
                processed_input['mel2note'] = mel2note.cpu().numpy()

                if hparams.get('use_glide_embed', False):
                    glides = meta_data.get('note_glide', ['none'] * len(note_seq_use))
                    if len(glides) != len(note_seq_use):
                        glides = ['none'] * len(note_seq_use)
                    processed_input['note_glide'] = np.array(
                        [self.glide_map.get(x, 0) for x in glides], dtype=np.int64
                    )

                frame_midi_pitch = torch.gather(F.pad(note_midi_t, [1, 0], value=0), 0, mel2note)
                global midi_smooth
                if midi_smooth is None:
                    midi_smooth = SinusoidalSmoothingConv1d(
                        round(hparams.get('midi_smooth_width', 0.06) / self.timestep)
                    ).eval().to(self.device)
                smoothed_midi_pitch = midi_smooth(frame_midi_pitch[None])[0]
                processed_input['base_pitch'] = smoothed_midi_pitch.cpu().numpy()

            if hparams.get('predict_pitch', False) or self.predict_variances:
                processed_input['pitch'] = pitch.cpu().numpy()
                processed_input['uv'] = uv_arr

            # ------------------------------------------------------------------
            # Energy extraction (RMS in dB + Sinusoidal smoothing)
            # ------------------------------------------------------------------
            if self.predict_energy:
                energy = None
                energy_from_wav = False
                if self.prefer_ds:
                    energy_seq = self.load_attr_from_ds(ds_id, name, 'energy', idx=ds_seg_idx)
                    if energy_seq is not None:
                        energy = resample_align_curve(
                            np.array(energy_seq.split(), np.float32),
                            original_timestep=float(self.load_attr_from_ds(ds_id, name, 'energy_timestep', idx=ds_seg_idx)),
                            target_timestep=self.timestep,
                            align_length=length
                        )
                if energy is None and waveform is not None:
                    energy = get_energy_librosa(
                        waveform, length,
                        hop_size=hparams['hop_size'], win_size=hparams['win_size']
                    ).astype(np.float32)
                    energy_from_wav = True

                if energy_from_wav and energy is not None:
                    global energy_smooth
                    if energy_smooth is None:
                        energy_smooth = SinusoidalSmoothingConv1d(
                            round(hparams.get('energy_smooth_width', 0.06) / self.timestep)
                        ).eval().to(self.device)
                    energy = energy_smooth(torch.from_numpy(energy).to(self.device)[None])[0].cpu().numpy().astype(np.float32)

                if energy is not None:
                    processed_input['energy'] = energy

            # ------------------------------------------------------------------
            # Harmonic / Aperiodic Decomposition for Breathiness, Voicing, Tension
            # ------------------------------------------------------------------
            if (self.predict_breathiness or self.predict_voicing or self.predict_tension) and waveform is not None:
                dec_waveform = DecomposedWaveform(
                    waveform, samplerate=hparams['audio_sample_rate'], f0=f0 * (~uv_arr),
                    hop_size=hparams['hop_size'], fft_size=hparams['fft_size'], win_size=hparams['win_size'],
                    algorithm=_resolve_hnsep_algorithm()
                )
            else:
                dec_waveform = None

            if self.predict_breathiness:
                breathiness = None
                breathiness_from_wav = False
                if self.prefer_ds:
                    breathiness_seq = self.load_attr_from_ds(ds_id, name, 'breathiness', idx=ds_seg_idx)
                    if breathiness_seq is not None:
                        breathiness = resample_align_curve(
                            np.array(breathiness_seq.split(), np.float32),
                            original_timestep=float(self.load_attr_from_ds(ds_id, name, 'breathiness_timestep', idx=ds_seg_idx)),
                            target_timestep=self.timestep,
                            align_length=length
                        )
                if breathiness is None and dec_waveform is not None:
                    breathiness = get_breathiness(dec_waveform, None, None, length=length)
                    breathiness_from_wav = True

                if breathiness_from_wav and breathiness is not None:
                    global breathiness_smooth
                    if breathiness_smooth is None:
                        breathiness_smooth = SinusoidalSmoothingConv1d(
                            round(hparams.get('breathiness_smooth_width', 0.06) / self.timestep)
                        ).eval().to(self.device)
                    breathiness = breathiness_smooth(torch.from_numpy(breathiness).to(self.device)[None])[0].cpu().numpy().astype(np.float32)

                if breathiness is not None:
                    processed_input['breathiness'] = breathiness

            if self.predict_voicing:
                voicing = None
                voicing_from_wav = False
                if self.prefer_ds:
                    voicing_seq = self.load_attr_from_ds(ds_id, name, 'voicing', idx=ds_seg_idx)
                    if voicing_seq is not None:
                        voicing = resample_align_curve(
                            np.array(voicing_seq.split(), np.float32),
                            original_timestep=float(self.load_attr_from_ds(ds_id, name, 'voicing_timestep', idx=ds_seg_idx)),
                            target_timestep=self.timestep,
                            align_length=length
                        )
                if voicing is None and dec_waveform is not None:
                    voicing = get_voicing(dec_waveform, None, None, length=length)
                    voicing_from_wav = True

                if voicing_from_wav and voicing is not None:
                    global voicing_smooth
                    if voicing_smooth is None:
                        voicing_smooth = SinusoidalSmoothingConv1d(
                            round(hparams.get('voicing_smooth_width', 0.06) / self.timestep)
                        ).eval().to(self.device)
                    voicing = voicing_smooth(torch.from_numpy(voicing).to(self.device)[None])[0].cpu().numpy().astype(np.float32)

                if voicing is not None:
                    processed_input['voicing'] = voicing

            if self.predict_tension:
                tension = None
                tension_from_wav = False
                if self.prefer_ds:
                    tension_seq = self.load_attr_from_ds(ds_id, name, 'tension', idx=ds_seg_idx)
                    if tension_seq is not None:
                        tension = resample_align_curve(
                            np.array(tension_seq.split(), np.float32),
                            original_timestep=float(self.load_attr_from_ds(ds_id, name, 'tension_timestep', idx=ds_seg_idx)),
                            target_timestep=self.timestep,
                            align_length=length
                        )
                if tension is None and dec_waveform is not None:
                    tension = get_tension_base_harmonic(dec_waveform, None, None, length=length, domain='logit')
                    tension_from_wav = True

                if tension_from_wav and tension is not None:
                    global tension_smooth
                    if tension_smooth is None:
                        tension_smooth = SinusoidalSmoothingConv1d(
                            round(hparams.get('tension_smooth_width', 0.06) / self.timestep)
                        ).eval().to(self.device)
                    tension = tension_smooth(torch.from_numpy(tension).to(self.device)[None])[0].cpu().numpy().astype(np.float32)

                if tension is not None:
                    processed_input['tension'] = tension

            self._processed_count += 1
            return processed_input

        except Exception as e:
            log_exception(
                e,
                f"เกิดข้อผิดพลาดในการประมวลผล Variance Item '{item_name}'",
                f"Error processing Variance Item '{item_name}'",
                code="DS-BIN-007",
                fix_th="ตรวจสอบไฟล์เสียง ค่าพารามิเตอร์ใน config และ transcriptions.csv ของรายการนี้",
                fix_en="Inspect the audio file, config parameters, and transcriptions.csv entry for this item.",
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        finally:
            if self._processed_count > 0 and self._processed_count % 50 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    def arrange_data_augmentation(self, data_iterator):
        return {}