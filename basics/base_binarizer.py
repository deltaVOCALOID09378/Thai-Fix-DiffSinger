# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: base_binarizer.py
# Version: 1.1
# Location: basics/
# Function: Base data processing and binarization for training datasets
# Credit: Made And Checked By DELTA SYNTH & All Agentic AI Engine
#         Original by DiffSinger / RVC Project
# ==============================================================================

import gc
import json
import pathlib
import pickle
import shutil
import sys
import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from utils.bilingual_logger import (
    format_bilingual_error,
    log_exception,
    log_warn,
)
from utils.hparams import hparams
from utils.hybrid_engine import HybridAugmentExecutor
from utils.indexed_datasets import IndexedDatasetBuilder
from utils.multiprocess_utils import chunked_multiprocess_run
from utils.phoneme_utils import load_phoneme_dictionary
from utils.plot import distribution_to_figure


class BinarizationError(Exception):
    pass


class BaseBinarizer:
    """
        Base class for data processing.
        1. *process* and *process_data_split*:
            process entire data, generate the train-test split (support parallel processing);
        2. *process_item*:
            process singe piece of data;
        3. *get_pitch*:
            infer the pitch using some algorithm;
        4. *get_align*:
            get the alignment using 'mel2ph' format (see https://arxiv.org/abs/1905.09263).
        5. phoneme encoder, voice encoder, etc.
    """

    def __init__(self, datasets=None, data_attrs=None):
        if datasets is None:
            datasets = hparams['datasets']
        self.datasets = datasets
        self.raw_data_dirs = [pathlib.Path(ds['raw_data_dir']) for ds in self.datasets]
        self.binary_data_dir = pathlib.Path(hparams['binary_data_dir'])
        self.data_attrs = [] if data_attrs is None else data_attrs

        self.binarization_args = hparams['binarization_args']
        self.augmentation_args = hparams.get('augmentation_args', {}) or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.spk_map = {}
        self.spk_ids = None
        self.build_spk_map()

        self.lang_map = {}
        self.dictionaries = hparams['dictionaries']
        self.build_lang_map()

        self.items = {}
        self.item_names: list = None
        self._train_item_names: list = None
        self._valid_item_names: list = None

        self.phoneme_dictionary = load_phoneme_dictionary()
        self.timestep = hparams['hop_size'] / hparams['audio_sample_rate']

    def build_spk_map(self):
        spk_ids = [ds.get('spk_id') for ds in self.datasets]
        assigned_spk_ids = {spk_id for spk_id in spk_ids if spk_id is not None}
        idx = 0
        for i in range(len(spk_ids)):
            if spk_ids[i] is not None:
                continue
            while idx in assigned_spk_ids:
                idx += 1
            spk_ids[i] = idx
            assigned_spk_ids.add(idx)
        assert max(spk_ids) < hparams['num_spk'], \
            f'Index in spk_id sequence {spk_ids} is out of range. All values should be smaller than num_spk.'

        for spk_id, dataset in zip(spk_ids, self.datasets):
            spk_name = dataset['speaker']
            if spk_name in self.spk_map and self.spk_map[spk_name] != spk_id:
                raise ValueError(f'Invalid speaker ID assignment. Name \'{spk_name}\' is assigned '
                                 f'with different speaker IDs: {self.spk_map[spk_name]} and {spk_id}.')
            self.spk_map[spk_name] = spk_id
        self.spk_ids = spk_ids

        print("| spk_map: ", self.spk_map)

    def build_lang_map(self):
        assert len(self.dictionaries.keys()) <= hparams['num_lang'], \
            'Number of languages must not be greater than num_lang!'
        for dataset in self.datasets:
            assert dataset['language'] in self.dictionaries, f'Unrecognized language name: {dataset["language"]}'

        for lang_id, lang_name in enumerate(sorted(self.dictionaries.keys()), start=1):
            self.lang_map[lang_name] = lang_id

        print("| lang_map: ", self.lang_map)

    def load_meta_data(self, raw_data_dir: pathlib.Path, ds_id, spk, lang) -> dict:
        raise NotImplementedError()

    def split_train_valid_set(self, prefixes: list):
        prefixes = {str(pr): 1 for pr in prefixes}
        valid_item_names = {}
        for prefix in deepcopy(prefixes):
            if prefix in self.item_names:
                valid_item_names[prefix] = 1
                prefixes.pop(prefix)
        for prefix in deepcopy(prefixes):
            matched = False
            for name in self.item_names:
                if name.startswith(prefix):
                    valid_item_names[name] = 1
                    matched = True
            if matched:
                prefixes.pop(prefix)
        if len(prefixes) != 0:
            warnings.warn(
                f'The following rules in test_prefixes have no matching names in the dataset: {", ".join(prefixes.keys())}',
                category=UserWarning
            )

        valid_item_names = list(valid_item_names.keys())
        assert len(valid_item_names) > 0, 'Validation set is empty!'
        valid_item_names_set = set(valid_item_names)
        train_item_names = [x for x in self.item_names if x not in valid_item_names_set]
        assert len(train_item_names) > 0, 'Training set is empty!'

        return train_item_names, valid_item_names

    @property
    def train_item_names(self):
        return self._train_item_names

    @property
    def valid_item_names(self):
        return self._valid_item_names

    def meta_data_iterator(self, prefix):
        if prefix == 'train':
            item_names = self.train_item_names
        else:
            item_names = self.valid_item_names
        for item_name in item_names:
            meta_data = self.items[item_name]
            yield item_name, meta_data

    def _release_split_caches(self):
        """Release GPU/LRU model caches and module-level binarizer globals between splits."""
        try:
            from modules.pe import clear_pe_cache
            clear_pe_cache()
        except Exception:
            pass

        try:
            from utils.decomposed_waveform import clear_sep_cache
            clear_sep_cache()
        except Exception:
            pass

        for mod_name in ('preprocessing.variance_binarizer', 'preprocessing.acoustic_binarizer'):
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            reset_fn = getattr(mod, 'reset_worker_globals', None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:
                    pass
            else:
                for attr in (
                    'pitch_extractor',
                    'midi_smooth',
                    'energy_smooth',
                    'breathiness_smooth',
                    'voicing_smooth',
                    'tension_smooth',
                ):
                    if hasattr(mod, attr):
                        setattr(mod, attr, None)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def process(self):
        test_prefixes = []
        for ds_id, dataset in enumerate(self.datasets):
            items = self.load_meta_data(
                pathlib.Path(dataset['raw_data_dir']),
                ds_id=ds_id, spk=dataset['speaker'], lang=dataset['language']
            )
            self.items.update(items)
            test_prefixes.extend(
                f'{ds_id}:{prefix}'
                for prefix in dataset.get('test_prefixes', [])
            )
        self.item_names = sorted(list(self.items.keys()))
        self._train_item_names, self._valid_item_names = self.split_train_valid_set(test_prefixes)

        self.binary_data_dir.mkdir(parents=True, exist_ok=True)

        spk_map_fn = self.binary_data_dir / 'spk_map.json'
        with open(spk_map_fn, 'w', encoding='utf-8') as f:
            json.dump(self.spk_map, f, ensure_ascii=False)
        lang_map_fn = self.binary_data_dir / 'lang_map.json'
        with open(lang_map_fn, 'w', encoding='utf-8') as f:
            json.dump(self.lang_map, f, ensure_ascii=False)
        for lang, dict_path in hparams['dictionaries'].items():
            shutil.copy(dict_path, self.binary_data_dir / f'dictionary-{lang}.txt')
        self.check_coverage()

        train_num_workers = int(self.binarization_args.get('num_workers', 0) or 0)
        apply_augmentation = any(
            isinstance(aug_cfg, dict) and bool(aug_cfg.get('enabled', False))
            for aug_cfg in (self.augmentation_args or {}).values()
        )

        try:
            self.process_dataset('valid')
            if train_num_workers > 0:
                self._release_split_caches()
            self.process_dataset(
                'train',
                num_workers=train_num_workers,
                apply_augmentation=apply_augmentation
            )
        except KeyboardInterrupt:
            log_warn(
                "ผู้ใช้ยกเลิกกระบวนการ Binarization กลางคัน",
                "Binarization process was interrupted by user.",
                code="DS-BIN-009",
            )
            sys.exit(-1)
        except Exception as e:
            log_exception(
                e,
                "เกิดข้อผิดพลาดร้ายแรงระหว่างกระบวนการ Binarization",
                "Fatal error during binarization",
                code="DS-BIN-010",
                show_traceback=False,
            )
            raise
        finally:
            self._release_split_caches()

    def check_coverage(self):
        ph_idx_required = set(range(1, len(self.phoneme_dictionary)))
        ph_idx_occurred = set()
        ph_idx_count_map = {
            idx: 0
            for idx in ph_idx_required
        }

        for item_name in self.items:
            ph_idx_occurred.update(self.items[item_name]['ph_seq'])
            for idx in self.items[item_name]['ph_seq']:
                ph_idx_count_map[idx] += 1
        ph_count_map = {
            self.phoneme_dictionary.decode_one(idx, scalar=False): count
            for idx, count in ph_idx_count_map.items()
        }

        def display_phoneme(phoneme):
            if isinstance(phoneme, tuple):
                return f'({", ".join(phoneme)})'
            return phoneme

        print('===== Phoneme Distribution Summary =====')
        keys = sorted(ph_count_map.keys(), key=lambda v: v[0] if isinstance(v, tuple) else v)
        for i, key in enumerate(keys):
            if i == len(ph_count_map) - 1:
                end = '\n'
            elif i % 10 == 9:
                end = ',\n'
            else:
                end = ', '
            key_disp = display_phoneme(key)
            print(f'{key_disp}: {ph_count_map[key]}', end=end)

        xs = [display_phoneme(k) for k in keys]
        ys = [ph_count_map[k] for k in keys]
        fig = distribution_to_figure(
            title='Phoneme Distribution Summary',
            x_label='Phoneme', y_label='Number of occurrences',
            items=xs, values=ys, rotate=len(self.dictionaries) > 1
        )
        filename = self.binary_data_dir / 'phoneme_distribution.jpg'
        try:
            fig.savefig(fname=filename,
                        bbox_inches='tight',
                        pad_inches=0.25)
        finally:
            plt.close(fig)
        print(f'| save summary to \'{filename}\'')

        if ph_idx_occurred != ph_idx_required:
            missing_phones = sorted({
                self.phoneme_dictionary.decode_one(idx, scalar=False)
                for idx in ph_idx_required.difference(ph_idx_occurred)
            }, key=lambda v: v[0] if isinstance(v, tuple) else v)
            log_warn(
                f"พบโฟนีมในพจนานุกรมที่ยังไม่ปรากฏในชุดข้อมูล (โหมด fine-tune ใช้งานต่อได้): {missing_phones}",
                f"Uncovered phonemes in dataset (normal for fine-tune mode): {missing_phones}",
                code="DS-BIN-006",
            )

    def process_dataset(self, prefix, num_workers=0, apply_augmentation=False):
        args = []
        total_sec = {k: 0.0 for k in self.spk_map}
        total_raw_sec = {k: 0.0 for k in self.spk_map}
        extra_info = {'names': {}, 'ph_texts': {}, 'spk_ids': {}, 'spk_names': {}, 'lengths': {}}
        max_no = -1

        for item_name, meta_data in self.meta_data_iterator(prefix):
            args.append([item_name, meta_data, self.binarization_args])

        total_submitted = len(args)
        succeeded_raw = 0
        failed_raw = 0

        aug_map = self.arrange_data_augmentation(self.meta_data_iterator(prefix)) if apply_augmentation else {}
        builder = IndexedDatasetBuilder(self.binary_data_dir, prefix=prefix, allowed_attr=self.data_attrs)

        def _record_item(_item, is_aug=False):
            nonlocal total_sec, total_raw_sec, extra_info, max_no
            if _item is None:
                return
            item_no = builder.add_item(_item)
            max_no = max(max_no, item_no)
            for k, v in _item.items():
                if isinstance(v, np.ndarray):
                    if k not in extra_info:
                        extra_info[k] = {}
                    extra_info[k][item_no] = v.shape[0]
            extra_info['names'][item_no] = _item['name'].split(':', 1)[-1]
            extra_info['ph_texts'][item_no] = _item['ph_text']
            extra_info['spk_ids'][item_no] = _item['spk_id']
            extra_info['spk_names'][item_no] = _item['spk_name']
            extra_info['lengths'][item_no] = _item['length']
            if not is_aug:
                total_raw_sec[_item['spk_name']] += _item['seconds']
            total_sec[_item['spk_name']] += _item['seconds']

        use_hybrid_aug = bool(hparams.get('hybrid_cpu_gpu', True)) and bool(aug_map)
        aug_executor = HybridAugmentExecutor() if use_hybrid_aug else None

        def postprocess(_item):
            nonlocal succeeded_raw, failed_raw
            if _item is None:
                failed_raw += 1
                return
            succeeded_raw += 1
            _record_item(_item, is_aug=False)

            tasks = aug_map.get(_item['name'], [])
            if not tasks:
                return

            if aug_executor is not None:
                # Submit CPU augmentation tasks asynchronously while GPU processes next item
                for task in tasks:
                    ready_aug = aug_executor.submit(task['func'], _item, **task['kwargs'])
                    if ready_aug is not None:
                        _record_item(ready_aug, is_aug=True)
            else:
                for task in tasks:
                    aug_item = task['func'](_item, **task['kwargs'])
                    _record_item(aug_item, is_aug=True)

        try:
            if num_workers > 0:
                for item in tqdm(
                        chunked_multiprocess_run(self.process_item, args, num_workers=num_workers),
                        total=total_submitted
                ):
                    postprocess(item)
            else:
                for a in tqdm(args):
                    item = self.process_item(*a)
                    postprocess(item)

            if aug_executor is not None:
                for ready_aug in aug_executor.drain_all():
                    _record_item(ready_aug, is_aug=True)

            if total_submitted > 0 and succeeded_raw == 0:
                raise BinarizationError(
                    format_bilingual_error(
                        f"รายการทั้งหมด {total_submitted} รายการในชุด '{prefix}' ล้มเหลวระหว่างการ Binarize (สำเร็จ 0 รายการ)",
                        f"All {total_submitted} items in '{prefix}' split failed during binarization (0 succeeded).",
                        code="DS-BIN-001",
                        fix_th="ตรวจสอบ error ของแต่ละรายการด้านบน (เช่น พาธไฟล์เสียง, พจนานุกรมโฟนีม, ค่า hparams หรือ VRAM) แล้วแก้ไขก่อนรันใหม่",
                        fix_en="Inspect the per-item errors above (e.g., WAV paths, phoneme dictionary, hparams, or VRAM) and fix before re-running.",
                    )
                )

            if failed_raw > 0:
                log_warn(
                    f"ชุดข้อมูล '{prefix}' ประมวลผลสำเร็จ {succeeded_raw}/{total_submitted} รายการ และล้มเหลว/ถูกข้าม {failed_raw} รายการ",
                    f"Split '{prefix}' processed {succeeded_raw}/{total_submitted} items successfully; {failed_raw} item(s) failed or were skipped.",
                    code="DS-BIN-002",
                    fix_th="ตรวจสอบ log ด้านบนสำหรับรายการที่ถูกข้าม หากจำนวนที่ล้มเหลวสูงควรตรวจสอบไฟล์เสียงและ transcriptions.csv",
                    fix_en="Review the skipped-item logs above; if failure rate is high, verify your WAV files and transcriptions.csv.",
                )

            for k in extra_info:
                assert set(extra_info[k]) == set(range(max_no + 1)), 'Item numbering is not consecutive.'
                extra_info[k] = list(map(lambda x: x[1], sorted(extra_info[k].items(), key=lambda x: x[0])))
        finally:
            if aug_executor is not None:
                aug_executor.shutdown()
            builder.finalize()
            gc.collect()

        if prefix == "train":
            extra_info.pop("names", None)
            extra_info.pop("ph_texts", None)
            extra_info.pop("spk_names", None)
        with open(self.binary_data_dir / f"{prefix}.meta", "wb") as f:
            pickle.dump(extra_info, f)
        if apply_augmentation:
            raw_duration = sum(total_raw_sec.values())
            total_duration = sum(total_sec.values())
            ratio = f'{total_duration / raw_duration:.2f}x' if raw_duration > 0 else 'n/a (zero source duration)'
            print(f"| {prefix} total duration (before augmentation): {raw_duration:.2f}s")
            print(f"| {prefix} respective duration (before augmentation): " + ', '.join(f'{k}={v:.2f}s' for k, v in total_raw_sec.items()))
            print(f"| {prefix} total duration (after augmentation): {total_duration:.2f}s ({ratio})")
            print(f"| {prefix} respective duration (after augmentation): " + ', '.join(f'{k}={v:.2f}s' for k, v in total_sec.items()))
        else:
            print(f"| {prefix} total duration: {sum(total_raw_sec.values()):.2f}s")
            print(f"| {prefix} respective duration: " + ', '.join(f'{k}={v:.2f}s' for k, v in total_raw_sec.items()))

    def arrange_data_augmentation(self, data_iterator):
        """
        Code for all types of data augmentation should be added here.
        """
        raise NotImplementedError()

    def process_item(self, item_name, meta_data, binarization_args):
        raise NotImplementedError()