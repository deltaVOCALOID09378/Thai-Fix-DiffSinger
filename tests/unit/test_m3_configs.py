# ==============================================================================
# File Name: test_m3_configs.py
# Version: 1.0
# Target Folder: tests/unit/
# Purpose: Milestone 3 regression tests for Zero-Sprawl Tier-1 configs, thin presets,
#          language packs, tracked phoneme dictionaries, and duplicate/conflict hygiene.
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# ==============================================================================

from __future__ import annotations

import importlib.util
import pathlib
import re
import subprocess
import sys
import types

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_phoneme_dictionary_cls():
    """Import real PhonemeDictionary even in lightweight venvs lacking numpy/torch."""
    try:
        from utils.phoneme_utils import PhonemeDictionary

        return PhonemeDictionary
    except ModuleNotFoundError:
        saved = {
            k: sys.modules.get(k)
            for k in ("utils", "utils.hparams", "utils.phoneme_utils")
        }
        try:
            utils_pkg = types.ModuleType("utils")
            utils_pkg.__path__ = [str(REPO_ROOT / "utils")]
            hparams_mod = types.ModuleType("utils.hparams")
            hparams_mod.hparams = {}
            sys.modules["utils"] = utils_pkg
            sys.modules["utils.hparams"] = hparams_mod

            spec = importlib.util.spec_from_file_location(
                "utils.phoneme_utils",
                REPO_ROOT / "utils" / "phoneme_utils.py",
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.PhonemeDictionary
        finally:
            for key, old_mod in saved.items():
                if old_mod is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = old_mod


PhonemeDictionary = _load_phoneme_dictionary_cls()


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _resolve_config_chain(config_path: pathlib.Path, seen: set[pathlib.Path] | None = None) -> dict:
    resolved_path = config_path.resolve()
    seen = set() if seen is None else set(seen)
    assert resolved_path not in seen, f"Circular base_config reference detected: {resolved_path}"
    seen.add(resolved_path)

    raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"YAML root must be a mapping: {config_path}"

    merged: dict = {}
    base_configs = raw.get("base_config") or []
    if isinstance(base_configs, str):
        base_configs = [base_configs]
    for base_rel in base_configs:
        base_path = (REPO_ROOT / base_rel).resolve()
        if not base_path.is_file():
            base_path = (resolved_path.parent / base_rel).resolve()
        assert base_path.is_file(), f"Missing base_config '{base_rel}' referenced by {config_path}"
        merged = _deep_merge(merged, _resolve_config_chain(base_path, seen))

    return _deep_merge(merged, raw)


def test_all_yaml_files_under_configs_are_valid_dicts():
    yaml_files = sorted(
        list((REPO_ROOT / "configs").rglob("*.yaml"))
        + list((REPO_ROOT / "configs").rglob("*.yml"))
    )
    # 3 base + 2 thai presets + 3 templates + 5 packs * 3 files = 23 YAML files
    assert len(yaml_files) >= 23, f"Expected at least 23 config YAML files, found {len(yaml_files)}"
    for yml_path in yaml_files:
        parsed = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and len(parsed) > 0, (
            f"Config file must parse to a non-empty YAML mapping: {yml_path.relative_to(REPO_ROOT)}"
        )


def test_base_config_has_clean_defaults():
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    assert base["pl_trainer_strategy"] == {
        "name": "auto",
        "process_group_backend": "nccl",
        "find_unused_parameters": False,
    }
    assert base["hybrid_cpu_gpu"] is True
    assert base["hybrid_auto_tune"] is True
    assert base["hybrid_cpu_fallback_on_oom"] is True
    assert base["datasets"] == []
    assert base["finetune_enabled"] is False
    assert base["audio_sample_rate"] == 44100


def test_tier1_acoustic_base_config_is_clean_and_complete():
    raw = yaml.safe_load((REPO_ROOT / "configs" / "acoustic.yaml").read_text(encoding="utf-8"))
    resolved = _resolve_config_chain(REPO_ROOT / "configs" / "acoustic.yaml")

    assert raw["base_config"] == ["configs/base.yaml"]
    assert raw["dictionaries"] == {}
    assert raw["datasets"] == []
    assert raw["finetune_enabled"] is False
    assert raw["finetune_ckpt_path"] is None
    assert isinstance(raw["pl_trainer_strategy"], dict)
    assert raw["pl_trainer_strategy"]["name"] == "auto"

    required_keys = {
        "task_cls",
        "binarizer_cls",
        "vocoder",
        "vocoder_ckpt",
        "audio_sample_rate",
        "audio_num_mel_bins",
        "hop_size",
        "fft_size",
        "win_size",
        "fmin",
        "fmax",
        "augmentation_args",
        "energy_smooth_width",
        "breathiness_smooth_width",
        "voicing_smooth_width",
        "tension_smooth_width",
        "diffusion_type",
        "backbone_type",
        "backbone_args",
        "shallow_diffusion_args",
        "main_loss_type",
        "optimizer_args",
        "lr_scheduler_args",
        "dataset_size_key",
        "permanent_ckpt_start",
        "permanent_ckpt_interval",
        "hybrid_cpu_gpu",
    }
    missing = required_keys - set(resolved.keys())
    assert not missing, f"configs/acoustic.yaml missing required keys: {sorted(missing)}"
    assert resolved["task_cls"] == "training.acoustic_task.AcousticTask"
    assert resolved["binarizer_cls"] == "preprocessing.acoustic_binarizer.AcousticBinarizer"
    assert resolved["audio_sample_rate"] == 44100
    assert resolved["energy_smooth_width"] == pytest.approx(0.06)
    assert resolved["breathiness_smooth_width"] == pytest.approx(0.06)
    assert resolved["voicing_smooth_width"] == pytest.approx(0.06)
    assert resolved["tension_smooth_width"] == pytest.approx(0.06)


def test_tier1_variance_base_config_is_clean_and_complete():
    raw = yaml.safe_load((REPO_ROOT / "configs" / "variance.yaml").read_text(encoding="utf-8"))
    resolved = _resolve_config_chain(REPO_ROOT / "configs" / "variance.yaml")

    assert raw["base_config"] == ["configs/base.yaml"]
    assert raw["dictionaries"] == {}
    assert raw["datasets"] == []
    assert raw["finetune_enabled"] is False
    assert raw["finetune_ckpt_path"] is None
    assert isinstance(raw["pl_trainer_strategy"], dict)
    assert raw["pl_trainer_strategy"]["name"] == "auto"

    required_keys = {
        "task_cls",
        "binarizer_cls",
        "audio_sample_rate",
        "hop_size",
        "fft_size",
        "win_size",
        "midi_smooth_width",
        "energy_smooth_width",
        "breathiness_smooth_width",
        "voicing_smooth_width",
        "tension_smooth_width",
        "predict_dur",
        "predict_pitch",
        "predict_energy",
        "predict_breathiness",
        "predict_voicing",
        "predict_tension",
        "dur_prediction_args",
        "melody_encoder_args",
        "pitch_prediction_args",
        "variances_prediction_args",
        "lambda_dur_loss",
        "lambda_pitch_loss",
        "lambda_var_loss",
        "main_loss_type",
        "optimizer_args",
        "lr_scheduler_args",
        "dataset_size_key",
        "permanent_ckpt_start",
        "permanent_ckpt_interval",
        "hybrid_cpu_gpu",
    }
    missing = required_keys - set(resolved.keys())
    assert not missing, f"configs/variance.yaml missing required keys: {sorted(missing)}"
    assert resolved["task_cls"] == "training.variance_task.VarianceTask"
    assert resolved["binarizer_cls"] == "preprocessing.variance_binarizer.VarianceBinarizer"
    assert resolved["audio_sample_rate"] == 44100
    assert resolved["midi_smooth_width"] == pytest.approx(0.06)
    assert resolved["energy_smooth_width"] == pytest.approx(0.06)
    assert resolved["breathiness_smooth_width"] == pytest.approx(0.06)
    assert resolved["voicing_smooth_width"] == pytest.approx(0.06)
    assert resolved["tension_smooth_width"] == pytest.approx(0.06)
    assert "log_offset" in resolved["dur_prediction_args"]
    assert "pitd_norm_min" in resolved["pitch_prediction_args"]
    assert "repeat_bins" in resolved["pitch_prediction_args"]
    assert "total_repeat_bins" in resolved["variances_prediction_args"]


THIN_PRESET_SPECS = [
    ("configs/acoustic_thai_finetune.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 3),
    ("configs/variance_thai_finetune.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 3),
    ("configs/packs/pack_1_full_7lang/acoustic_config.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 7),
    ("configs/packs/pack_1_full_7lang/variance_config.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 7),
    ("configs/packs/pack_2_basic_3lang/acoustic_config.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 3),
    ("configs/packs/pack_2_basic_3lang/variance_config.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 3),
    ("configs/packs/pack_3_asia_4lang/acoustic_config.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 4),
    ("configs/packs/pack_3_asia_4lang/variance_config.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 4),
    ("configs/packs/pack_4_asia_5lang/acoustic_config.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 5),
    ("configs/packs/pack_4_asia_5lang/variance_config.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 5),
    ("configs/packs/pack_5_global_15lang/acoustic_config.yaml", "configs/acoustic.yaml", "training.acoustic_task.AcousticTask", 15),
    ("configs/packs/pack_5_global_15lang/variance_config.yaml", "configs/variance.yaml", "training.variance_task.VarianceTask", 15),
]


@pytest.mark.parametrize("rel_path,expected_base,expected_task,expected_num_lang", THIN_PRESET_SPECS)
def test_thin_presets_and_packs_inherit_cleanly_without_duplication(
    rel_path: str,
    expected_base: str,
    expected_task: str,
    expected_num_lang: int,
):
    cfg_path = REPO_ROOT / rel_path
    assert cfg_path.is_file(), f"Missing preset/pack config: {rel_path}"

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    resolved = _resolve_config_chain(cfg_path)

    # Must inherit directly from acoustic.yaml or variance.yaml, never duplicate architecture keys
    assert raw["base_config"] == [expected_base]
    duplicated_arch_keys = {
        "backbone_args",
        "shallow_diffusion_args",
        "dur_prediction_args",
        "pitch_prediction_args",
        "variances_prediction_args",
        "melody_encoder_args",
        "vocoder",
        "audio_sample_rate",
        "hop_size",
        "fft_size",
    } & set(raw.keys())
    assert not duplicated_arch_keys, (
        f"Thin preset {rel_path} must not duplicate base architecture keys: {sorted(duplicated_arch_keys)}"
    )

    assert raw["datasets"] == []
    assert resolved["task_cls"] == expected_task
    assert isinstance(resolved["pl_trainer_strategy"], dict)
    assert resolved["pl_trainer_strategy"]["name"] == "auto"
    assert resolved["num_lang"] == expected_num_lang
    assert len(resolved["dictionaries"]) == expected_num_lang

    # Core TH/EN/JA dictionaries must always exist on disk
    for lang in ("th", "en", "ja"):
        assert lang in resolved["dictionaries"], f"{rel_path} missing '{lang}' dictionary"
        dict_file = REPO_ROOT / resolved["dictionaries"][lang]
        assert dict_file.is_file() and dict_file.stat().st_size > 0, (
            f"{rel_path} points to missing/empty '{lang}' dictionary: {dict_file}"
        )

    # merged_phoneme_groups must explicitly use ja/ prefix matching japanese_dict.txt
    assert resolved["merged_phoneme_groups"] == [
        ["ja/a", "th/a", "en/aa"],
        ["ja/i", "th/i", "en/iy"],
        ["ja/u", "th/u", "en/uw"],
        ["ja/e", "th/e", "en/eh"],
        ["ja/o", "th/o", "en/ow"],
    ]

    # Optimizer args must deep-merge cleanly (preserving optimizer_cls from base while overriding lr)
    assert resolved["optimizer_args"]["optimizer_cls"] == "modules.optimizer.muon.Muon_AdamW"
    assert resolved["optimizer_args"]["lr"] == pytest.approx(0.0004)


def test_thai_finetune_presets_use_separate_binary_dirs():
    aco = _resolve_config_chain(REPO_ROOT / "configs" / "acoustic_thai_finetune.yaml")
    var = _resolve_config_chain(REPO_ROOT / "configs" / "variance_thai_finetune.yaml")
    assert aco["binary_data_dir"] != var["binary_data_dir"]
    assert "acoustic" in aco["binary_data_dir"]
    assert "variance" in var["binary_data_dir"]


@pytest.mark.parametrize(
    "template_name,expected_base",
    [
        ("config_acoustic.yaml", "configs/acoustic.yaml"),
        ("config_variance.yaml", "configs/variance.yaml"),
        ("config_duration.yaml", "configs/variance.yaml"),
    ],
)
def test_templates_are_valid_and_have_dict_trainer_strategy(template_name: str, expected_base: str):
    tpl_path = REPO_ROOT / "configs" / "templates" / template_name
    raw = yaml.safe_load(tpl_path.read_text(encoding="utf-8"))
    resolved = _resolve_config_chain(tpl_path)

    assert raw["base_config"] == [expected_base]
    assert isinstance(raw["pl_trainer_strategy"], dict)
    assert raw["pl_trainer_strategy"]["name"] == "auto"
    assert isinstance(resolved["pl_trainer_strategy"], dict)
    assert resolved["pl_trainer_strategy"]["name"] == "auto"
    assert resolved["audio_sample_rate"] == 44100


def test_zero_numbered_duplicates_gdocs_or_removed_sprawl_files():
    excluded_top_dirs = {".git", "AI_Agent_Commands_And_Archive", ".agents", "__pycache__"}
    duplicate_pattern = re.compile(r"\(\d+\)")

    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        rel = path.relative_to(REPO_ROOT)
        if any(part in excluded_top_dirs for part in rel.parts):
            continue
        if path.suffix == ".gdoc" or duplicate_pattern.search(path.name):
            offenders.append(str(rel))

    assert offenders == [], f"Found stray conflict duplicate or .gdoc files: {sorted(offenders)}"

    removed_sprawl = [
        "configs/Kochujang_acoustic.yaml",
        "configs/Kochujang_variance.yaml",
        "configs/thai_singer_acoustic.yaml",
        "configs/thai_singer_variance.yaml",
        "utils/variance_kochujang_pc.yaml",
        "utils/phoneme_utils (1).py",
        "run_thai_finetune (3).py",
        "run_thai_finetune (1).bat",
        "CREDITS_PHONEMES.md.gdoc",
        "training/Thai_DiffSinger_Colab_Train.ipynb",
    ]
    still_present = [rel for rel in removed_sprawl if (REPO_ROOT / rel).exists()]
    assert still_present == [], f"Sprawl/duplicate files still exist: {still_present}"


@pytest.mark.parametrize(
    "dict_name,min_entries,expected_phonemes",
    [
        ("thai_dict.txt", 60, {"a", "i", "u", "e", "o", "kh", "ng", "Ua", "k_", "cl"}),
        ("japanese_dict.txt", 90, {"a", "i", "u", "e", "o", "k", "sh", "ts", "N", "cl"}),
        ("arpasing_dict.txt", 50, {"aa", "ae", "ah", "eh", "iy", "ow", "uw", "dh", "jh", "th", "ng"}),
    ],
)
def test_standard_dictionaries_exist_and_are_valid_word_to_phoneme_files(
    dict_name: str,
    min_entries: int,
    expected_phonemes: set[str],
):
    dict_path = REPO_ROOT / "dictionaries" / dict_name
    assert dict_path.is_file(), f"Standard dictionary missing: {dict_path}"

    lines = [
        ln.strip()
        for ln in dict_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(lines) >= min_entries, f"{dict_name} has only {len(lines)} entries (expected >= {min_entries})"

    seen_phonemes: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        assert "\t" in line, f"{dict_name}:{idx} missing tab separator: {line!r}"
        word, ph_str = line.split("\t", 1)
        assert word.strip(), f"{dict_name}:{idx} empty word token"
        phs = ph_str.split()
        assert phs, f"{dict_name}:{idx} empty phoneme sequence"
        for ph in phs:
            assert "/" not in ph, f"{dict_name}:{idx} phoneme contains reserved '/': {ph!r}"
            seen_phonemes.add(ph)

    missing_ph = expected_phonemes - seen_phonemes
    assert not missing_ph, f"{dict_name} missing expected phonemes: {sorted(missing_ph)}"


def test_phoneme_dictionary_parses_3lang_preset_and_merges_vowel_groups():
    preset = _resolve_config_chain(REPO_ROOT / "configs" / "acoustic_thai_finetune.yaml")
    dicts = {lang: REPO_ROOT / rel for lang, rel in preset["dictionaries"].items()}

    pd = PhonemeDictionary(
        dictionaries=dicts,
        extra_phonemes=preset["extra_phonemes"],
        merged_groups=preset["merged_phoneme_groups"],
    )

    assert pd.vocab_size > 100
    # Cross-lingual merged vowels must map to the exact same token ID
    for ja_ph, th_ph, en_ph in [
        ("ja/a", "th/a", "en/aa"),
        ("ja/i", "th/i", "en/iy"),
        ("ja/u", "th/u", "en/uw"),
        ("ja/e", "th/e", "en/eh"),
        ("ja/o", "th/o", "en/ow"),
    ]:
        ja_id = pd._phone_to_id[ja_ph]
        th_id = pd._phone_to_id[th_ph]
        en_id = pd._phone_to_id[en_ph]
        assert ja_id == th_id == en_id, f"Expected merged IDs for {(ja_ph, th_ph, en_ph)}, got {(ja_id, th_id, en_id)}"
        assert pd.is_cross_lingual(ja_ph)
        assert pd.is_cross_lingual(th_ph)
        assert pd.is_cross_lingual(en_ph)

    # Encoding smoke check across all 3 languages + extra silence/breath tokens
    assert pd.encode(["SP", "kh", "a", "AP"], lang="th") == [
        pd.encode_one("SP", lang="th"),
        pd.encode_one("kh", lang="th"),
        pd.encode_one("a", lang="th"),
        pd.encode_one("AP", lang="th"),
    ]
    assert pd.encode(["hh", "eh", "l", "ow"], lang="en")
    assert pd.encode(["k", "a", "N"], lang="ja")


def test_gitignore_tracks_dictionaries_and_ignores_runtime_sprawl():
    dict_ignore = (REPO_ROOT / "dictionaries" / ".gitignore").read_text(encoding="utf-8")
    assert "*.txt" not in dict_ignore.splitlines(), "dictionaries/.gitignore must not ignore *.txt dictionaries"

    root_ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_pattern in ("data/*/config_*.yaml", "checkpoints/", "* (1).*", "*.gdoc"):
        assert required_pattern in root_ignore, f"Root .gitignore missing pattern: {required_pattern}"

    # Verify real git check-ignore behavior
    for dict_rel in (
        "dictionaries/thai_dict.txt",
        "dictionaries/japanese_dict.txt",
        "dictionaries/arpasing_dict.txt",
    ):
        res = subprocess.run(
            ["git", "check-ignore", dict_rel],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 1, f"{dict_rel} is still ignored by git!"

    for ignored_sample in (
        "data/my_singer/config_acoustic.yaml",
        "checkpoints/my_exp/config.yaml",
        "configs/test (1).yaml",
        "dictionaries/test.gdoc",
    ):
        res = subprocess.run(
            ["git", "check-ignore", ignored_sample],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{ignored_sample} should be ignored by git!"
