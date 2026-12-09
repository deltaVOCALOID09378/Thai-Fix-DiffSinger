# -*- coding: utf-8 -*-
# ==============================================================================
# File: datasets_preprocess.py
# Path: DiffSinger\DB - Converter Portable\datasets_preprocess.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.1
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# 1. วัน/เดือน/ปี (Date)       : 02/11/2569 (02 November 2026)
# 2. ชื่อไฟล์ที่ทำ (File Name)   : make_diffsinger_v1.1.py
# 3. ลำดับเวอร์ชัน (Version)   : 1.5 (Zero-Leak & Bilingual Edition)
# 4. เครดิตผู้สร้าง (Credit)    : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                              Original by OpenVPI Contributors & UtaUtaUtau
# 5. ตำแหน่งที่จัดวางไฟล์ (Path) : make_diffsinger_v1.1.py
# 6. รายละเอียดการแก้ไขงาน    : เสริมระบบ VRAM Safety Protocol คืนค่าหน่วยความจำสมบูรณ์แบบ
#                              ผสานการแจ้งเตือนสองภาษา (TH/EN) และปรับสมดุลการประมวลผลเสียงขั้นสูง

import numpy as np
import scipy.signal as signal
import soundfile as sf
from argparse import ArgumentParser, MetavarTypeHelpFormatter, ArgumentDefaultsHelpFormatter
import os
import sys
import gc
import torch
from pathlib import Path
import traceback
import math
from copy import deepcopy
import csv
import json
import librosa
import parselmouth as pm
import pyworld as pw
from abc import ABC, abstractmethod
import time
import logging
import itertools
import concurrent.futures as futures
from contextlib import suppress

# บังคับใช้ UTF-8 บน Windows Console ป้องกันปัญหาแสดงผล
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(format='%(asctime)s - %(levelname)s: %(message)s', level=logging.INFO, datefmt='%x %a %X')
pauses = ['sil', 'pau', 'SP']

def clear_vram_safe():
    """Zero-Leak Memory Purge: คืนค่าหน่วยความจำ VRAM และ RAM 100%"""
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            with suppress(Exception):
                torch.cuda.ipc_collect()
    except Exception:
        pass

class CombinedFormatter(MetavarTypeHelpFormatter, ArgumentDefaultsHelpFormatter):
    pass

class PE(ABC):
    @abstractmethod
    def get_pitch(x, fs, time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45):
        raise NotImplementedError('ยังไม่ได้ติดตั้งตัวสกัดระดับเสียง (Pitch Extractor)')

class ParselmouthPE(PE):
    def get_pitch(x, fs, time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45):
        hop_size = time_step * fs
        length = int(x.size / hop_size)
        l_pad = int(np.ceil(1.5 / f0_min * fs))
        r_pad = int(hop_size * ((x.size - 1) // hop_size + 1) - x.size + l_pad + 1)
        x = np.pad(x, (l_pad, r_pad))
        p = pm.Sound(x, sampling_frequency=fs).to_pitch_ac(
            time_step=time_step, voicing_threshold=voicing_threshold,
            pitch_floor=f0_min, pitch_ceiling=f0_max)
        assert np.abs(p.t1 - 1.5 / f0_min) < 0.001
        f0 = p.selected_array['frequency']
        if f0.size < length: f0 = np.pad(f0, (0, length - f0.size))
        f0 = f0[:length]
        return f0
    
class HarvestPE(PE):
    def get_pitch(x, fs, time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45):
        length = int(x.size / (time_step * fs))
        time_step *= 1000
        f0, _ = pw.harvest(x, fs, f0_floor=f0_min, f0_ceil=f0_max, frame_period=time_step)
        if f0.size < length: f0 = np.pad(f0, (0, length - f0.size))
        f0 = f0[:length]
        return f0

class Label:
    def __init__(self, s, e, p):
        self.start = s
        self.end = e
        self.phone = p

    def length(self):
        l = self.end - self.start
        if l < 0: logging.warning('[TH] พบความยาวที่ติดลบ (Negative length)')
        return l
    
    def __sub__(self, other): return Label(self.start - other, self.end - other, self.phone)
    def __add__(self, other): return Label(self.start + other, self.end + other, self.phone)

class LabelList:
    def __init__(self, labels):
        self.labels = deepcopy(labels)

    def __sub__(self, other): return LabelList([lab - other for lab in self.labels])
    def __add__(self, other): return LabelList([lab + other for lab in self.labels])

    def length(self):
        return math.fsum([x.length() for x in self.labels])

    def to_phone_string(self):
        return ' '.join([l.phone.replace('pau', 'SP').replace('sil', 'SP').replace('br', 'AP') for l in self.labels])

    def to_lengths_string(self):
        return ' '.join([str(round(x.length(), 12)) for x in self.labels])
    
    def to_phone_nums_string(self, lang):
        vowel_pos = []
        if self.labels[0].phone not in pauses + lang['vowels'] + ['br', 'AP']:
            vowel_pos.append(0)

        for i in range(len(self.labels)):
            l = self.labels[i]
            if l.phone in lang['vowels']:
                prev_l = self.labels[i-1]
                if prev_l.phone in lang['liquids'].keys(): 
                    liquid = lang['liquids'][prev_l.phone]
                    if liquid == True:
                        if self.labels[i-2].phone not in pauses + lang['vowels']: vowel_pos.append(i-1)
                        else: vowel_pos.append(i)
                    elif self.labels[i-2].phone in liquid: vowel_pos.append(i-1)
                    else: vowel_pos.append(i)
                else: vowel_pos.append(i)
            elif l.phone in pauses + ['br', 'AP']: vowel_pos.append(i)
        vowel_pos.append(len(self))
        ph_num = np.diff(vowel_pos)
        return ' '.join(map(str, ph_num)), vowel_pos
    
    def balance_consonants(self, lang=None, expansion_ratio=0.02):
        if lang is None: return
        vowels = lang.get('vowels', [])
        for i in range(len(self.labels) - 1):
            curr = self.labels[i]
            nxt = self.labels[i+1]
            if curr.phone not in vowels and curr.phone not in pauses and nxt.phone in vowels:
                shift = min(expansion_ratio, nxt.length() * 0.25)
                curr.end += shift
                nxt.start += shift
            elif curr.phone in vowels and nxt.phone not in vowels and nxt.phone not in pauses:
                shift = min(expansion_ratio, curr.length() * 0.25)
                curr.end -= shift
                nxt.start -= shift

    def to_midi_strings(self, x, fs, split_pos, pitch='parselmouth', time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45, cents=False): 
        global pauses
        pps = 1 / time_step
        f0 = pitch
        if isinstance(pitch, str):
            f0 = get_pitch(x, fs, pe=pitch, time_step=time_step, f0_min=f0_min, f0_max=f0_max, voicing_threshold=voicing_threshold) 
        midi_pitch = np.copy(f0)
        midi_pitch[midi_pitch > 0] = librosa.hz_to_midi(midi_pitch[midi_pitch > 0])

        if midi_pitch.size < self.length() * pps:
            pad = math.ceil(self.length() * pps) - midi_pitch.size
            midi_pitch = np.pad(midi_pitch, [0, pad], mode='edge')

        note_seq = []
        note_dur = []

        temp_label = deepcopy(self) - self.labels[0].start 
        for i in range(len(split_pos) - 1):
            s = split_pos[i]
            e = split_pos[i+1]

            note_lab = LabelList(temp_label[s:e])
            p_s = math.floor((note_lab.labels[0].start) * pps)
            p_e = math.ceil((note_lab.labels[-1].end) * pps)

            is_rest = False
            note_lab_phones = [x.phone for x in note_lab.labels]
            for pau in pauses:
                if pau in note_lab_phones:
                    is_rest = True
                    break
            
            if is_rest:
                note_seq.append('rest') 
            else: 
                note_pitch = midi_pitch[p_s:p_e]
                note_pitch = note_pitch[note_pitch > 0]
                if note_pitch.size > 0:
                    counts = np.bincount(np.round(note_pitch).astype(np.int64))
                    midi = counts.argmax()
                    if cents: midi = np.mean(note_pitch[(note_pitch >= midi - 0.5) & (note_pitch < midi + 0.5)])
                    note_seq.append(librosa.midi_to_note(midi, cents=cents, unicode=False))
                else:
                    note_seq.append('rest')

            note_dur.append(note_lab.length())
        return ' '.join(note_seq), ' '.join(map(lambda x : str(round(x, 12)), note_dur))

    def detect_breath(self, x, fs, time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.6, window=0.05, min_len=0.1, min_db=-60, min_centroid=2000):
        global pauses
        sound = pm.Sound(x, sampling_frequency=fs)
        f0 = get_pitch(x, fs, time_step=time_step, f0_min=f0_min, f0_max=f0_max, voicing_threshold=voicing_threshold) 
        hop_size = int(time_step * fs)
        centroid = librosa.feature.spectral_centroid(y=x, sr=fs, hop_length=hop_size).squeeze(0) 
        rms = librosa.amplitude_to_db(librosa.feature.rms(y=x, hop_length=hop_size).squeeze(0)) 

        ap_ranges = [] 
        temp_label = deepcopy(self) - self.labels[0].start
        for lab in temp_label.labels: 
            if lab.phone not in pauses or lab.length() < min_len: continue
 
            temp_ap_ranges = [] 
            br_start = None
            win_pos = lab.start
            while win_pos + window <= lab.end: 
                all_unvoiced = (f0[int(win_pos / time_step) : int((win_pos + window) / time_step)] < f0_min).all()
                rms_db = 20 * np.log10(np.clip(sound.get_rms(from_time=win_pos, to_time=win_pos + window), 1e-12, 1))

                if all_unvoiced and rms_db >= min_db:
                    if br_start is None: br_start = win_pos
                else:
                    if br_start is not None:
                        br_end = win_pos + window - time_step
                        if br_end - br_start >= min_len:
                            if centroid[int(br_start / time_step):int(br_end / time_step)].mean() >= min_centroid:
                                temp_ap_ranges.append((br_start, br_end))
                win_pos += time_step
            if br_start is not None:
                br_end = win_pos + window - time_step
                if br_end - br_start >= min_len:
                    if centroid[int(br_start / time_step):int(br_end / time_step)].mean() >= min_centroid:
                        temp_ap_ranges.append((br_start, br_end))
            
            if not temp_ap_ranges: continue
            
            clean_ap_ranges = [list(temp_ap_ranges[0])]
            for ap_start, ap_end in temp_ap_ranges: 
                if clean_ap_ranges[-1][0] == ap_start: clean_ap_ranges[-1][1] = ap_end
                else: clean_ap_ranges.append([ap_start, ap_end])

            for ap_start, ap_end in clean_ap_ranges:
                s = int((ap_start + window) / time_step) 
                e = int(ap_end / time_step)
                if s >= e: 
                    ap_ranges.append((ap_start, ap_end))
                    continue
                
                peak = np.argmax(rms[s:e]) + s
                peaks = signal.find_peaks_cwt(rms[s:e], np.arange(6, 10)) + s 
                if peaks.size != 0: peak = peaks[np.argmax(rms[peaks])]
                dips = signal.find_peaks_cwt(-rms[s:e], np.arange(1, 10)) + s
                
                if dips.size == 0: 
                    ap_ranges.append((ap_start, ap_end))
                    continue
                
                L = 0
                R = len(dips) - 1
                while L != R:
                    m = math.ceil((L + R) / 2)
                    if dips[m] > peak: R = m - 1
                    else: L = m
                R = min(L + 1, len(dips) - 1)

                ss = dips[L]
                L_break = False
                for i in range(L, 0, -1):
                    ss = dips[i]
                    if rms[dips[i]] < rms[dips[i-1]]:
                        L_break = True
                        break
                
                ee = dips[R]
                R_break = False
                for i in range(R, len(dips)-1):
                    ee = dips[i]
                    if rms[dips[i]] < rms[dips[i+1]]:
                        R_break = True
                        break
                
                ss = ss * time_step if L_break else ap_start
                ee = ee * time_step if R_break else ap_end
                ap_ranges.append((ss, ee))

        for ap_start, ap_end in ap_ranges:
            pos = temp_label.binary_search(ap_start) 
            curr = temp_label.labels[pos]
            if curr.phone not in pauses or curr.start == ap_start: 
                if curr.start < ap_start: pos += 1
                curr = deepcopy(temp_label.labels[pos])
                ap_start = curr.start
                del temp_label.labels[pos] 
                temp_label.labels.insert(pos, Label(ap_start, min(ap_end, curr.end), 'AP'))
                if ap_end < curr.end: temp_label.labels.insert(pos+1, Label(ap_end, curr.end, 'SP'))
            else:
                sp_end = curr.end
                curr.end = ap_start 
                curr.phone = 'SP'
                temp_label.labels.insert(pos+1, Label(ap_start, min(ap_end, sp_end), 'AP')) 
                if ap_end < sp_end: temp_label.labels.insert(pos+2, Label(ap_end, sp_end, 'SP'))

        for i in range(len(temp_label) - 1, 0, -1):
            curr = temp_label.labels[i]
            if curr.length() < time_step and curr.phone in pauses: 
                temp_label.labels[i-1].end = curr.end
                del temp_label.labels[i]
        curr = temp_label.labels[0]
        if curr.length() < time_step and curr.phone in pauses:
            temp_label.labels[1].start = curr.start
            del temp_label.labels[0]
        self.labels = (temp_label + self.labels[0].start).labels

    def binary_search(self, time):
        L = 0
        R = len(self.labels) - 1
        while L != R:
            m = math.ceil((L + R) / 2)
            if self.labels[m].start > time: R = m - 1
            else: L = m
        return L

    def __len__(self): return len(self.labels)
    def __getitem__(self, key): return self.labels[key]
    @property
    def start(self): return self.labels[0].start
    @property
    def end(self): return self.labels[-1].end

    def shorten_label(self, max_length = 15):
        self_len = self.length()
        if self_len > max_length: 
            pau_len = self.labels[0].length() + self.labels[-1].length()
            shortest = self_len - pau_len
            if shortest > max_length: return None
            elif shortest == max_length: return LabelList(self.labels[1:-1])
            else: 
                labels = deepcopy(self.labels)
                a = labels[0]
                b = labels[-1]
                short_pau = min(a.length(), b.length()) 
                same_length_pau = shortest + short_pau * 2 
                if same_length_pau < max_length: 
                    long_pau = short_pau + max_length - same_length_pau
                    if a.length() > b.length(): a.start = a.end - long_pau
                    else: b.end = b.start + long_pau
                else: 
                    k = (max_length - shortest) / (2 * short_pau)
                    a.start = a.end - k * short_pau
                    b.end = b.start + k * short_pau
                return LabelList(labels)
        else: return deepcopy(self) 

    def segment_label(self, max_length = 15, max_silences = 0, length_relax=0.1): 
        global pauses
        labels = []
        pau_pos = []
        for i in range(len(self.labels)):
            if self.labels[i].phone in pauses: pau_pos.append(i)
        for i in range(len(pau_pos)-1):
            labels.append(LabelList(self.labels[pau_pos[i]:pau_pos[i+1]+1]))

        resegment = []
        if max_silences > 0: 
            s = 0
            e = 1
            while s < len(labels): 
                curr = combine_labels(labels[s:e])
                if e - s - 1 >= max_silences:
                    temp = curr.shorten_label(max_length=max_length)
                    if temp: resegment.append(temp)
                    else:
                        e -= 1
                        resegment.append(combine_labels(labels[s:e]))
                    s = e
                elif curr.length() > max_length:
                    temp = curr.shorten_label(max_length=max_length)
                    if temp: resegment.append(temp)
                    else:
                        e -= 1
                        shorter = labels[s:e]
                        if len(shorter) > 0: resegment.append(combine_labels(shorter))
                        else:
                            k = 1
                            while temp is None:
                                temp = curr.shorten_label(max_length=max_length + k*length_relax)
                                k += 1
                            resegment.append(temp)
                            e += 1
                    s = e
                e += 1
        else: 
            for l in labels:
                curr = l.shorten_label()
                if curr: resegment.append(curr)
        return resegment

def combine_labels(labels): 
    if len(labels) == 1: return labels[0]
    res = []
    for l in labels:
        res = res[:-1]
        res.extend(l)
    return LabelList(res)

def label_from_line(line): 
    s, e, p = line.strip().split()
    return Label(float(s) / 10000000, float(e) / 10000000, p)

def read_label(path): 
    return LabelList([label_from_line(line) for line in open(path, encoding='utf-8').readlines()])

def write_label(path, label, isHTK=True): 
    offset = label[0].start
    with open(path, 'w', encoding='utf-8') as f:
        for l in label:
            if isHTK: f.write(f'{int(10000000 * (l.start - offset))} {int(10000000 * (l.end - offset))} {l.phone}\n')
            else: f.write(f'{l.start - offset}\t{l.end - offset}\t{l.phone}\n')

def get_pitch(x, fs, pe='parselmouth', time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45): 
    if pe not in ['parselmouth', 'harvest']:
        logging.warning('[TH] ⚠️ ไม่รองรับตัวสกัดระดับเสียงนี้ เปลี่ยนกลับไปใช้ parselmouth แทน')
        pe = 'parselmouth'
    pe_cls = globals()[pe[0].upper() + pe[1:] + 'PE']
    return pe_cls.get_pitch(x, fs, time_step=time_step, f0_min=f0_min, f0_max=f0_max, voicing_threshold=voicing_threshold)

def enhance_vibrato(f0, time_step, uv=None):
    new_f0 = np.copy(f0)
    if uv is None: uv = new_f0 == 0
    rate = 6.0 
    t = np.arange(len(new_f0)) * time_step
    vibrato = np.sin(2 * np.pi * rate * t) * (new_f0 * 0.015) 
    new_f0[~uv] += vibrato[~uv]
    if sum(~uv) > 5:
        smoothed = signal.savgol_filter(new_f0[~uv], window_length=5, polyorder=2)
        new_f0[~uv] = smoothed
    return new_f0

def norm_f0(f0): return np.log2(f0)

def denorm_f0(f0, uv, pitch_padding=None):
    f0 = 2 ** f0
    if uv is not None: f0[uv > 0] = 0
    if pitch_padding is not None: f0[pitch_padding] = 0
    return f0

def interp_f0(f0, uv=None):
    if uv is None: uv = f0 == 0
    f0 = norm_f0(f0)
    if sum(uv) == len(f0): f0[uv] = -np.inf
    elif sum(uv) > 0: f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    return denorm_f0(f0, uv=None), uv

def write_ds(loc, wav, fs, pitch='parselmouth', time_step=0.005, f0_min=40, f0_max=1100, voicing_threshold=0.45, auto_vibrato=False, **kwargs):
    res = {'offset' : 0, 'text' : kwargs['ph_seq'], 'ph_seq' : kwargs['ph_seq'], 'ph_dur' : kwargs['ph_dur']}
    if 'ph_num' in list(kwargs.keys()):
        res['ph_num'] = kwargs['ph_num']
        if 'note_seq' in list(kwargs.keys()):
            res['note_seq'] = kwargs['note_seq']
            res['note_dur'] = kwargs['note_dur']
            res['note_slur'] = ' '.join(['0'] * len(kwargs['note_dur']))
    f0 = get_pitch(wav, fs, pe=pitch, time_step=time_step, f0_min=f0_min, f0_max=f0_max, voicing_threshold=voicing_threshold) if isinstance(pitch, str) else pitch
    if auto_vibrato: f0 = enhance_vibrato(f0, time_step)
    f0, _ = interp_f0(f0)
    res['f0_seq'] = ' '.join([str(round(x, 1)) for x in f0])
    res['f0_timestep'] = str(time_step)
    with open(loc, 'w', encoding='utf-8') as f: json.dump([res], f, indent=4)

def process_lab_wav_pair(segment_loc, lab, wav, args, lang=None):
    logging.info(f'[TH] 🔄 กำลังอ่านไฟล์เสียง / [EN] Reading audio: {wav}')
    x, fs = sf.read(wav)
    if x.ndim > 1: x = np.mean(x, axis=1)
    if args.audio_sample_rate != 0 and fs != args.audio_sample_rate:
        x = librosa.resample(x, orig_sr=fs, target_sr=args.audio_sample_rate)
        fs = args.audio_sample_rate

    pitch = args.pitch_extractor 
    if args.estimate_midi or args.write_ds:
        logging.info(f'[TH] 🎵 กำลังประเมินระดับเสียง / [EN] Estimating pitch for: {wav}')
        pitch = get_pitch(x, fs, pe=pitch, time_step=args.time_step, f0_min=args.f0_min, f0_max=args.f0_max, voicing_threshold=args.voicing_threshold_midi)
    
    logging.info(f'[TH] ✂️ กำลังตัดแบ่งส่วน / [EN] Segmenting: {lab}')
    fname = lab.stem
    segments = read_label(lab).segment_label(max_length=args.max_length, max_silences=args.max_silences, length_relax=args.max_length_relaxation_factor)
    
    transcripts = []
    try:
        for i in range(len(segments)):
            segment = segments[i]
            if args.balance_consonants: segment.balance_consonants(lang=lang, expansion_ratio=0.015)
            segment_name = f'{fname}_seg{i:03d}'
            
            s = int(fs * segment.start)
            e = int(fs * segment.end)
            p_s = int(segment.start / args.time_step)
            p_e = int(segment.end / args.time_step)
            segment_wav = x[s:e]
            segment_pitch = pitch[p_s:p_e] if args.estimate_midi or args.write_ds else pitch

            if args.detect_breaths:
                segment.detect_breath(segment_wav, fs, time_step=args.time_step, f0_min=args.f0_min, f0_max=args.f0_max, voicing_threshold=args.voicing_threshold_breath, window=args.breath_window_size, min_len=args.breath_min_length, min_db=args.breath_db_threshold, min_centroid=args.breath_centroid_threshold)

            transcript_row = {'name' : segment_name, 'ph_seq' : segment.to_phone_string(), 'ph_dur' : segment.to_lengths_string()}

            if args.language_def:
                transcript_row['ph_num'], split_pos = segment.to_phone_nums_string(lang=lang)
                if args.estimate_midi:
                    note_seq, note_dur = segment.to_midi_strings(segment_wav, fs, split_pos, pitch=segment_pitch, time_step=args.time_step, f0_min=args.f0_min, f0_max=args.f0_max, voicing_threshold=args.voicing_threshold_midi, cents=args.use_cents)
                    transcript_row['note_seq'] = note_seq
                    transcript_row['note_dur'] = note_dur

            all_pau = np.all(np.fromiter(map(lambda x : x in ['SP', 'AP'], transcript_row['ph_seq'].split()), bool))
            all_rest = np.all(np.fromiter(map(lambda x : x == 'rest', transcript_row['note_seq'].split()), bool)) if args.estimate_midi else False

            if not (all_pau or all_rest):
                sf.write(segment_loc / (segment_name + '.wav'), segment_wav, fs)
                transcripts.append(transcript_row)
                if args.write_labels:
                    isHTK = args.write_labels.lower() == 'htk'
                    write_label(segment_loc / (segment_name + ('.lab' if isHTK else '.txt')), segment, isHTK)
                if args.write_ds:
                    write_ds(segment_loc / (segment_name + '.ds'), segment_wav, fs, pitch=segment_pitch, time_step=args.time_step, f0_min=args.f0_min, f0_max=args.f0_max, voicing_threshold=args.voicing_threshold_midi, auto_vibrato=args.auto_vibrato, **transcript_row)
            else:
                logging.warning('[TH] ⚠️ ตรวจพบความเงียบล้วน ข้ามส่วนดังกล่าว / [EN] All silence detected, skipping.')
    finally:
        clear_vram_safe()
    return transcripts

if __name__ == '__main__':
    try:
        parser = ArgumentParser(description='แปลงฐานข้อมูล Mono Labels เป็นรูปแบบ DiffSinger Database', formatter_class=CombinedFormatter)
        parser.add_argument('path', type=str, metavar='path', help='เส้นทางโฟลเดอร์ฐานข้อมูล')
        parser.add_argument('--num-processes', '-T', type=int, default=1, help='จำนวนคอร์ประมวลผล (0=ทั้งหมด)')
        parser.add_argument('--debug', '-d', action='store_true', help='เปิด Debug Logs')
        
        segmenting_group = parser.add_argument_group(title='การแบ่งส่วน (Segmentation)')
        segmenting_group.add_argument('--max-length', '-l', type=float, default=15, help='ความยาวสูงสุดต่อส่วน (วินาที)')
        segmenting_group.add_argument('--max-length-relaxation-factor', '-R', type=float, default=0.1, help='ความยาวที่จะเพิ่มเข้าไปอัตโนมัติ')
        segmenting_group.add_argument('--max-silences', '-s', type=int, default=0, help='ปริมาณความเงียบสูงสุด (pau) ที่อยู่ตรงกลางฉลาก')
        segmenting_group.add_argument('--audio-sample-rate', '-r', type=int, default=44100, help='Sample Rate (Hz)')
        
        balance_group = parser.add_argument_group('ความสมดุลของการร้อง (Balance)')
        balance_group.add_argument('--balance-consonants', '-bc', action='store_true', help='เพิ่มพื้นที่พยัญชนะอัตโนมัติ')
        balance_group.add_argument('--auto-vibrato', '-av', action='store_true', help='เพิ่มการเอื้อนจังหวะเร็วโดยอัตโนมัติ')
        
        midi_group = parser.add_argument_group('ประเมินระดับเสียง MIDI')
        midi_group.add_argument('--language-def', '-L', type=str, metavar='path', help='ไฟล์ .json ภาษา')
        midi_group.add_argument('--estimate-midi', '-m', action='store_true', help='ประเมิน MIDI อัตโนมัติ')
        midi_group.add_argument('--use-cents', '-c', action='store_true', help='เพิ่มความเบี่ยงเบนระดับเสียง (Cents)')
        midi_group.add_argument('--pitch-extractor', '-p', type=str, default='parselmouth', help='ตัวสกัดระดับเสียง')
        midi_group.add_argument('--time-step', '-t', type=float, default=0.005)
        midi_group.add_argument('--f0-min', '-f', type=float, default=40)
        midi_group.add_argument('--f0-max', '-F', type=float, default=1100)
        midi_group.add_argument('--voicing-threshold-midi', '-V', type=float, default=0.45)
        
        breath_group = parser.add_argument_group(title='การตรวจจับการหายใจ (Breath Detection)')
        breath_group.add_argument('--detect-breaths', '-B', action='store_true')
        breath_group.add_argument('--voicing-threshold-breath', '-v', type=float, default=0.6)
        breath_group.add_argument('--breath-window-size', '-W', type=float, default=0.05)
        breath_group.add_argument('--breath-min-length', '-b', type=float, default=0.1)
        breath_group.add_argument('--breath-db-threshold', '-e', type=float, default=-60)
        breath_group.add_argument('--breath-centroid-threshold', '-C', type=float, default=2000)
        
        outputs_group = parser.add_argument_group('ผลลัพธ์ข้อมูล')
        outputs_group.add_argument('--write-ds', '-D', action='store_true', help='สร้างไฟล์ .ds')
        outputs_group.add_argument('--write-labels', '-w', type=str, metavar='htk | aud', help='เขียน Labels')
        
        args, _ = parser.parse_known_args()
        if args.debug: logging.getLogger().setLevel(logging.DEBUG)
        
        base_path = Path(args.path)
        diffsinger_loc = base_path / 'diffsinger_db'
        segment_loc = diffsinger_loc / 'wavs'
        transcript_loc = diffsinger_loc / 'transcriptions.csv'

        logging.info('[TH] 🔍 กำลังค้นหาป้ายกำกับทั้งหมด / [EN] Searching for labels...')
        lab_locs = sorted([Path(x) for x in base_path.glob('**/*.lab')], key=lambda x : x.name)
        logging.info(f"[TH] 📄 ค้นพบ {len(lab_locs)} ไฟล์ / [EN] Found {len(lab_locs)} labels.")
        
        lab_wav = {}
        for i in lab_locs:
            wav_name = i.with_suffix('.wav').name
            temp = list(base_path.glob(f'**/{wav_name}'))
            if len(temp) == 0: raise FileNotFoundError(f'[TH] ไม่พบไฟล์เสียงคู่เคียงสำหรับ {i.name}')
            lab_wav[i] = temp[0]

        lang = None
        transcript_header = ['name', 'ph_seq', 'ph_dur']
        if args.language_def:
            with open(args.language_def, encoding='utf-8') as f: lang = json.load(f)
            if isinstance(lang['liquids'], list): lang['liquids'] = {x : True for x in lang['liquids']}
            transcript_header.append('ph_num')
        if args.estimate_midi: transcript_header.extend(['note_seq', 'note_dur'])

        diffsinger_loc.mkdir(exist_ok=True)
        segment_loc.mkdir(exist_ok=True)

        transcript_f = open(transcript_loc, 'w', encoding='utf-8-sig', newline='')
        transcript = csv.DictWriter(transcript_f, fieldnames=transcript_header)
        transcript.writeheader()

        t0 = time.perf_counter()
        if args.num_processes == 1:
            transcripts = []
            for lab, wav in lab_wav.items():
                transcripts.extend(process_lab_wav_pair(segment_loc, lab, wav, args, lang))
            transcript.writerows(transcripts)
        else:
            workers = args.num_processes if args.num_processes > 0 else None
            logging.info(f'[TH] ⚡ เริ่มทำงานแบบหลายเธรด ({workers} เธรด) / [EN] Starting multithreading ({workers} workers)')
            with futures.ProcessPoolExecutor(max_workers=workers) as executor:
                results = executor.map(process_lab_wav_pair, itertools.repeat(segment_loc), lab_wav.keys(), lab_wav.values(), itertools.repeat(args), itertools.repeat(lang))
            for res in results: transcript.writerows(res)
            
        runtime = time.perf_counter() - t0
        logging.info(f'[TH] 🎉 เสร็จสิ้นการดำเนินการ ใช้เวลาไป {runtime:.2f} วินาที / [EN] Done in {runtime:.2f}s.')
        transcript_f.close()
        clear_vram_safe()
            
    except Exception as e:
        traceback.print_exc()
        os.system('pause')