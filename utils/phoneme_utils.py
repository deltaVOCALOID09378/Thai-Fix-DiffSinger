# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date      : 23/12/2569 BE (23 December 2026 CE)
# 2. File      : phoneme_utils.py
# 3. Version   : 2.2 (UTF-8-SIG + Legacy Fallback + Cross-Language Auto-Resolve)
# 4. Credits   : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                Original by OpenVPI / DiffSinger Project
# 5. Location  : DiffSinger/utils/phoneme_utils.py
# 6. Changes   : [v2.0] Added utf-8-sig encoding, blank-line/space-delimiter
#                       resilience, and fallback when dictionaries={} or legacy
#                       'dictionary' is used.
#                [v2.1] Preserved 100% of v2.0 features + upgraded encode_one()
#                       with resolve_phone() cross-language lookup (TH/EN/JP)
#                       to eliminate KeyError on mixed-language datasets, while
#                       preserving explicit 'lang/phone' tokens in encode().
# ==============================================================================
import json
import pathlib
from typing import Dict, List, Union

from utils.hparams import hparams

PAD_INDEX = 0


class PhonemeDictionary:
    def __init__(
            self,
            dictionaries: Dict[str, pathlib.Path],
            extra_phonemes: List[str] = None,
            merged_groups: List[List[str]] = None
    ):
        # Step 1: Collect all phonemes
        all_phonemes = {'AP', 'SP'}
        if extra_phonemes:
            for ph in extra_phonemes:
                if '/' in ph:
                    lang, name = ph.split('/', maxsplit=1)
                    if lang not in dictionaries:
                        raise ValueError(
                            f"Invalid phoneme tag '{ph}' in extra phonemes: "
                            f"unrecognized language name '{lang}'."
                        )
                    if name in all_phonemes:
                        raise ValueError(
                            f"Invalid phoneme tag '{ph}' in extra phonemes: "
                            f"short name conflicts with existing tag."
                        )
                all_phonemes.add(ph)
        self._multi_langs = len(dictionaries) > 1
        self._langs = list(dictionaries.keys())
        for lang, dict_path in dictionaries.items():
            with open(dict_path, 'r', encoding='utf-8-sig') as dict_file:
                for raw_line in dict_file:
                    cleaned = raw_line.strip()
                    if not cleaned or cleaned.startswith('#'):
                        continue
                    if '\t' in cleaned:
                        _, phonemes = cleaned.split('\t', 1)
                    else:
                        parts = cleaned.split(None, 1)
                        if len(parts) < 2:
                            continue
                        _, phonemes = parts
                    phonemes = phonemes.split()
                    for phoneme in phonemes:
                        if phoneme in all_phonemes:
                            continue
                        if self._multi_langs:
                            all_phonemes.add(f'{lang}/{phoneme}')
                        else:
                            all_phonemes.add(phoneme)
        all_phonemes = sorted(all_phonemes)

        # Step 2: Parse merged phoneme groups
        if not merged_groups:
            merged_groups = []
        else:
            _merged_groups = []
            for group in merged_groups:
                _group = []
                for ph in group:
                    if '/' in ph:
                        lang, name = ph.split('/', maxsplit=1)
                        if lang not in dictionaries:
                            raise ValueError(
                                f"Invalid phoneme tag '{ph}' in merged phoneme groups: "
                                f"unrecognized language name '{lang}'."
                            )
                        element = ph if self._multi_langs else name
                    else:
                        element = ph
                    if element not in all_phonemes:
                        if '/' not in element and f'ja/{element}' in all_phonemes:
                            element = f'ja/{element}'
                        else:
                            raise ValueError(
                                f"Invalid phoneme tag '{ph}' in merged phoneme groups: "
                                f"not found in phoneme set."
                            )
                    _group.append(element)
                _merged_groups.append(_group)
            merged_groups = [set(phones) for phones in _merged_groups if len(phones) > 1]

        # Step 3: Build phoneme index
        # Union-find over phonemes: groups must merge transitively.
        _uf_parent = {}

        def _uf_find(p):
            while _uf_parent.get(p, p) != p:
                _uf_parent[p] = _uf_parent.get(_uf_parent[p], _uf_parent[p])
                p = _uf_parent[p]
            return p

        for g in merged_groups:
            it = iter(g)
            first = _uf_find(next(it))
            _uf_parent.setdefault(first, first)
            for p in it:
                _uf_parent[_uf_find(p)] = first

        _components: Dict[str, List[str]] = {}
        for p in _uf_parent:
            _components.setdefault(_uf_find(p), []).append(p)
        merged_groups = [sorted(c) for c in _components.values() if len(c) > 1]
        _phone_to_group = {p: g for g in merged_groups for p in g}

        idx = 1
        phone_to_id = {}
        id_to_phone = []
        cross_lingual_phonemes = set()
        for phoneme in all_phonemes:
            if phoneme in phone_to_id:
                continue
            merged_group = _phone_to_group.get(phoneme)
            if merged_group is not None:
                if any(alias not in phone_to_id for alias in merged_group):
                    for alias in merged_group:
                        if alias not in phone_to_id:
                            phone_to_id[alias] = idx
                    merged_from_langs = {
                        alias.split('/', maxsplit=1)[0]
                        if '/' in alias else None
                        for alias in merged_group
                    }
                    id_to_phone.append(tuple(merged_group))
                    idx += 1
                    if len(merged_from_langs) > 1:
                        cross_lingual_phonemes.update(ph for ph in merged_group if '/' in ph)
            else:
                phone_to_id[phoneme] = idx
                id_to_phone.append(phoneme)
                idx += 1
        self._phone_to_id: Dict[str, int] = phone_to_id
        self._id_to_phone: List[Union[str, tuple]] = id_to_phone
        self._cross_lingual_phonemes = frozenset(cross_lingual_phonemes)

    @property
    def vocab_size(self):
        return len(self._id_to_phone) + 1

    def __len__(self):
        return self.vocab_size

    @property
    def cross_lingual_phonemes(self):
        return self._cross_lingual_phonemes

    def is_cross_lingual(self, phone):
        return phone in self._cross_lingual_phonemes

    def resolve_phone(self, phone, lang=None):
        """Resolve a phoneme token across preferred language, bare token, and fallback languages."""
        phone = phone.strip()
        if phone in self._phone_to_id:
            return phone
        if '/' in phone:
            pref_lang, base = phone.split('/', maxsplit=1)
            if pref_lang == 'jp':
                pref_lang = 'ja'
        else:
            pref_lang, base = ('ja' if lang == 'jp' else lang), phone
        if not self._multi_langs:
            return base
        if pref_lang:
            cand = f'{pref_lang}/{base}'
            if cand in self._phone_to_id:
                return cand
        if base in self._phone_to_id:
            return base
        for other_lang in ('th', 'en', 'ja', *self._langs):
            cand = f'{other_lang}/{base}'
            if cand in self._phone_to_id:
                return cand
        for k in self._phone_to_id:
            if k.endswith(f'/{base}'):
                return k
        return f'{pref_lang}/{base}' if (pref_lang and self._multi_langs) else base

    def encode_one(self, phone, lang=None):
        resolved = self.resolve_phone(phone, lang=lang)
        return self._phone_to_id[resolved]

    def encode(self, sentence, lang=None):
        if isinstance(sentence, str):
            phones = sentence.strip().split()
        else:
            phones = sentence
        return [self.encode_one(phone, lang=lang) for phone in phones]

    def decode_one(self, idx, lang=None, scalar=True):
        if idx <= 0:
            return None
        phone = self._id_to_phone[idx - 1]
        if not scalar or isinstance(phone, str):
            return phone
        if lang is None or not self._multi_langs:
            return phone[0]
        for alias in phone:
            if alias.startswith(f'{lang}/'):
                return alias
        return phone[0]

    def decode(self, ids, lang=None, scalar=True):
        ids = list(ids)
        return ' '.join([
            self.decode_one(i, lang=lang, scalar=scalar)
            for i in ids
            if i >= 1
        ])

    def dump(self, filename):
        with open(filename, 'w', encoding='utf8') as fp:
            json.dump(self._phone_to_id, fp, ensure_ascii=False, indent=2)


def load_phoneme_dictionary() -> PhonemeDictionary:
    work_dir = pathlib.Path(hparams.get('work_dir') or '.')
    binary_dir = pathlib.Path(hparams.get('binary_data_dir') or '.')
    config_dicts = hparams.get('dictionaries')
    if isinstance(config_dicts, dict) and len(config_dicts) > 0:
        dicts = {}
        for lang, config_dict_path in config_dicts.items():
            candidates = [
                work_dir / f'dictionary-{lang}.txt',
                binary_dir / f'dictionary-{lang}.txt',
                pathlib.Path(config_dict_path) if config_dict_path else None,
                work_dir / 'dictionary.txt',
                binary_dir / 'dictionary.txt',
            ]
            found_path = next((p for p in candidates if p is not None and p.exists()), None)
            if found_path is None:
                raise FileNotFoundError(
                    f"Could not locate dictionary for language '{lang}' (checked {candidates[2]})."
                )
            dicts[lang] = found_path
    else:
        legacy_dict = hparams.get('dictionary') or hparams.get('g2p_dictionary')
        candidates = [
            work_dir / 'dictionary-custom.txt',
            work_dir / 'dictionary.txt',
            binary_dir / 'dictionary-custom.txt',
            binary_dir / 'dictionary.txt',
            pathlib.Path(legacy_dict) if legacy_dict else None,
            pathlib.Path('dictionaries/custom_dict.txt'),
        ]
        found_path = next((p for p in candidates if p is not None and p.exists()), None)
        if found_path is None:
            raise FileNotFoundError(
                "Could not locate dictionary file in work_dir, binary_data_dir, or config."
            )
        dicts = {'custom': found_path}
        hparams['dictionaries'] = {'custom': str(found_path)}
    return PhonemeDictionary(
        dictionaries=dicts,
        extra_phonemes=hparams.get('extra_phonemes'),
        merged_groups=hparams.get('merged_phoneme_groups')
    )