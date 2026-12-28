import argparse
import ast
import copy
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import yaml

try:
    from lightning.pytorch.utilities.rank_zero import rank_zero_only
except ModuleNotFoundError:
    def rank_zero_only(f):
        return f

from utils.bilingual_logger import format_bilingual_error
from utils.multiprocess_utils import is_main_process as mp_is_main_process

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

global_print_hparams = True
hparams = {}


class Args:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            self.__setattr__(k, v)


def resolve_repo_path(
    path: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve a path against base_dir (if provided and exists), CWD, then REPO_ROOT."""
    p = Path(path)
    if p.is_absolute():
        return p

    candidates = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / p)
    candidates.append(Path.cwd() / p)
    candidates.append(REPO_ROOT / p)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    if base_dir is not None and str(path).startswith('.'):
        return (Path(base_dir) / p).resolve()
    return (REPO_ROOT / p).resolve()


def override_config(old_config: dict, new_config: dict):
    """Recursively merge new_config into old_config, safely guarding scalar/None-to-dict overrides."""
    if not isinstance(new_config, dict):
        return
    for k, v in new_config.items():
        if isinstance(v, dict) and isinstance(old_config.get(k), dict):
            override_config(old_config[k], v)
        elif isinstance(v, dict):
            old_config[k] = copy.deepcopy(v)
        else:
            old_config[k] = v


def write_yaml_atomic(path: Union[str, Path], data: dict) -> Path:
    """Write UTF-8 YAML to a temporary sibling file and atomically replace target via os.replace()."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=str(target.parent),
            prefix=f'.{target.name}.',
            suffix='.tmp',
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            yaml.safe_dump(data, tmp_file, allow_unicode=True, sort_keys=False)
            tmp_file.flush()
            try:
                os.fsync(tmp_file.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def parse_hparam_value(raw_value: Any, existing_value: Any = None) -> Any:
    """Safely parse a CLI --hparams string value without using eval()."""
    if not isinstance(raw_value, str):
        return raw_value

    s = raw_value.strip()
    if s == '':
        return ''

    s_lower = s.lower()
    if s_lower == 'true':
        return True
    if s_lower == 'false':
        return False
    if s_lower in ('none', 'null'):
        return None

    if isinstance(existing_value, bool):
        if s_lower in ('1', 'yes', 'on'):
            return True
        if s_lower in ('0', 'no', 'off'):
            return False
        raise ValueError(
            format_bilingual_error(
                f"ค่าบูลีนไม่ถูกต้องสำหรับ --hparams: '{raw_value}' (รองรับ true/false)",
                f"Invalid boolean value in --hparams: '{raw_value}' (expected true/false).",
                code="DS-CFG-004",
                fix_th="ระบุค่าเป็น true หรือ false เช่น hybrid_cpu_gpu=false",
                fix_en="Specify true or false, e.g. hybrid_cpu_gpu=false.",
            )
        )

    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (int, float, bool, str, list, dict, tuple, set)) or parsed is None:
            if (
                isinstance(existing_value, float)
                and isinstance(parsed, int)
                and not isinstance(parsed, bool)
            ):
                return float(parsed)
            return parsed
    except (ValueError, SyntaxError):
        pass

    if isinstance(existing_value, int) and not isinstance(existing_value, bool):
        try:
            return int(s)
        except ValueError:
            pass
    elif isinstance(existing_value, float):
        try:
            return float(s)
        except ValueError:
            pass

    return s


def _split_hparams_str(hparams_str: str) -> list:
    """Split a comma-separated --hparams string while respecting brackets and quotes."""
    entries = []
    buf = []
    depth = 0
    in_quote = None
    escaped = False

    for ch in hparams_str:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == '\\' and in_quote is not None:
            buf.append(ch)
            escaped = True
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
            continue
        if ch in ('[', '{', '('):
            depth += 1
            buf.append(ch)
            continue
        if ch in (']', '}', ')'):
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == ',' and depth == 0:
            item = ''.join(buf).strip()
            if item:
                entries.append(item)
            buf = []
            continue
        buf.append(ch)

    tail = ''.join(buf).strip()
    if tail:
        entries.append(tail)
    return entries


def _apply_hparam_override(target: dict, key: str, raw_value: str) -> None:
    """Apply a flat or dotted nested key override into target dict."""
    parts = [p.strip() for p in key.split('.') if p.strip()]
    if not parts:
        raise ValueError(
            format_bilingual_error(
                f"ชื่อคีย์ใน --hparams ว่างเปล่า: '{key}={raw_value}'",
                f"Empty key in --hparams override: '{key}={raw_value}'.",
                code="DS-CFG-004",
                fix_th="ระบุรูปแบบ key=value ให้ถูกต้อง เช่น binarization_args.num_workers=0",
                fix_en="Use valid key=value syntax, e.g. binarization_args.num_workers=0.",
            )
        )
    cur = target
    for part in parts[:-1]:
        existing = cur.get(part)
        if not isinstance(existing, dict):
            existing = {}
            cur[part] = existing
        cur = existing
    leaf = parts[-1]
    existing_val = cur.get(leaf, None)
    cur[leaf] = parse_hparam_value(raw_value, existing_value=existing_val)


def _load_config_chain_internal(
    config_fn: Union[str, Path],
    loaded_config: set,
    config_chains: list,
    base_dir: Optional[Union[str, Path]] = None,
) -> dict:
    resolved_path = resolve_repo_path(config_fn, base_dir=base_dir)
    if not resolved_path.exists():
        raise FileNotFoundError(
            format_bilingual_error(
                f"ไม่พบไฟล์ตั้งค่า (Config): {config_fn} (พาธที่ค้นหา: {resolved_path})",
                f"Config file not found: {config_fn} (resolved path: {resolved_path}).",
                code="DS-CFG-001",
                fix_th="ตรวจสอบพาธของ --config หรือ base_config ในไฟล์ YAML ว่าถูกต้องและมีไฟล์อยู่จริง",
                fix_en="Verify that the --config path and all base_config entries exist.",
            )
        )

    try:
        with open(resolved_path, encoding='utf-8') as f:
            raw_data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(
            format_bilingual_error(
                f"รูปแบบไฟล์ YAML ไม่ถูกต้อง: {resolved_path} ({exc})",
                f"Invalid YAML syntax in config file: {resolved_path} ({exc}).",
                code="DS-CFG-002",
                fix_th="ตรวจสอบการเยื้องบรรทัด (indentation) เครื่องหมายโคลอน และเครื่องหมายคำพูดในไฟล์ YAML",
                fix_en="Check YAML indentation, colons, and quoting in the config file.",
            )
        ) from exc

    if raw_data is None:
        hparams_ = {}
    elif not isinstance(raw_data, dict):
        raise ValueError(
            format_bilingual_error(
                f"โครงสร้างระดับบนสุดของไฟล์ YAML ต้องเป็น mapping (key: value) แต่พบ {type(raw_data).__name__}: {resolved_path}",
                f"Top-level YAML config must be a mapping (dict), got {type(raw_data).__name__}: {resolved_path}.",
                code="DS-CFG-003",
                fix_th="ตรวจสอบว่าไฟล์ YAML มีรูปแบบ key: value ที่ถูกต้อง",
                fix_en="Ensure the YAML file defines a valid key: value mapping at the root.",
            )
        )
    else:
        hparams_ = raw_data

    resolved_key = str(resolved_path)
    loaded_config.add(resolved_key)

    base_cfg = hparams_.get('base_config')
    if base_cfg:
        ret_hparams = {}
        if not isinstance(base_cfg, list):
            base_cfg = [base_cfg]
        hparams_['base_config'] = base_cfg
        for c in base_cfg:
            if not c:
                continue
            child_resolved = resolve_repo_path(c, base_dir=resolved_path.parent)
            if str(child_resolved) not in loaded_config:
                override_config(
                    ret_hparams,
                    _load_config_chain_internal(
                        child_resolved,
                        loaded_config,
                        config_chains,
                        base_dir=resolved_path.parent,
                    ),
                )
        override_config(ret_hparams, hparams_)
    else:
        ret_hparams = hparams_

    config_chains.append(str(config_fn))
    return ret_hparams


def load_config_chain(config_fn: Union[str, Path]) -> dict:
    """Recursively load a YAML config and its base_config chain without mutating global hparams."""
    loaded_config = set()
    config_chains = []
    return _load_config_chain_internal(config_fn, loaded_config, config_chains)


def set_hparams(config='', exp_name='', hparams_str='', print_hparams=True, global_hparams=True):
    """
        Load hparams from multiple sources:
        1. config chain (i.e. first load base_config, then load config);
        2. if reset == False, load from the (auto-saved) complete config file ('config.yaml')
           which contains all settings and does not rely on base_config;
        3. load from argument --hparams or hparams_str, as temporary modification.
    """
    if config == '':
        parser = argparse.ArgumentParser(description='neural music')
        parser.add_argument('--config', type=str, default='',
                            help='location of the data corpus')
        parser.add_argument('--exp_name', type=str, default='', help='exp_name')
        parser.add_argument('--hparams', type=str, default='',
                            help='location of the data corpus')
        parser.add_argument('--infer', action='store_true', help='infer')
        parser.add_argument('--reset', action='store_true', help='reset hparams')
        args, unknown = parser.parse_known_args()

        tmp_args_hparams = _split_hparams_str(args.hparams) if args.hparams.strip() != '' else []
        tmp_args_hparams.extend(_split_hparams_str(hparams_str) if hparams_str.strip() != '' else [])
        args.hparams = ','.join(tmp_args_hparams)
    else:
        args = Args(config=config, exp_name=exp_name, hparams=hparams_str,
                    infer=False, reset=False)

    args_work_dir = ''
    if args.exp_name != '':
        args.work_dir = args.exp_name
        args_work_dir = os.path.join('checkpoints', args.work_dir)

    config_chains = []
    loaded_config = set()

    global hparams
    if args.config == '' and args_work_dir == '':
        raise ValueError(
            format_bilingual_error(
                "ต้องระบุอย่างน้อย --config หรือ --exp_name อย่างใดอย่างหนึ่ง",
                "Either --config or --exp_name must be specified.",
                code="DS-CFG-001",
                fix_th="ส่งพารามิเตอร์ --config <path/to/config.yaml> หรือ --exp_name <experiment_name>",
                fix_en="Pass --config <path/to/config.yaml> or --exp_name <experiment_name>.",
            )
        )

    saved_hparams = {}
    ckpt_config_path = os.path.join(args_work_dir, 'config.yaml')
    if args_work_dir != '' and os.path.exists(ckpt_config_path):
        try:
            with open(ckpt_config_path, encoding='utf-8') as f:
                loaded_saved = yaml.safe_load(f) or {}
            if isinstance(loaded_saved, dict):
                saved_hparams.update(loaded_saved)
        except yaml.YAMLError as exc:
            raise ValueError(
                format_bilingual_error(
                    f"ไฟล์ config ที่บันทึกไว้เสียหาย: {ckpt_config_path} ({exc})",
                    f"Corrupted saved checkpoint config: {ckpt_config_path} ({exc}).",
                    code="DS-CFG-002",
                    fix_th="ใช้แฟล็ก --reset เพื่อสร้างไฟล์ checkpoints/<exp>/config.yaml ใหม่จาก --config",
                    fix_en="Pass --reset to regenerate checkpoints/<exp>/config.yaml from --config.",
                )
            ) from exc

    hparams_ = {}
    if args.config != '':
        hparams_.update(_load_config_chain_internal(args.config, loaded_config, config_chains))

    if not args.reset:
        hparams_.update(saved_hparams)
    hparams_['work_dir'] = args_work_dir

    if args.hparams != "":
        for new_hparam in _split_hparams_str(args.hparams):
            if '=' not in new_hparam:
                raise ValueError(
                    format_bilingual_error(
                        f"รูปแบบ --hparams ไม่ถูกต้อง (ไม่มีเครื่องหมาย '='): '{new_hparam}'",
                        f"Invalid --hparams entry (missing '='): '{new_hparam}'.",
                        code="DS-CFG-004",
                        fix_th="ใช้รูปแบบ key=value คั่นด้วยจุลภาค เช่น hybrid_cpu_gpu=false,binarization_args.num_workers=0",
                        fix_en="Use comma-separated key=value pairs, e.g. hybrid_cpu_gpu=false,binarization_args.num_workers=0.",
                    )
                )
            k, v = new_hparam.split('=', 1)
            _apply_hparam_override(hparams_, k.strip(), v)

    @rank_zero_only
    def dump_hparams():
        if args_work_dir != '' and (not os.path.exists(ckpt_config_path) or args.reset) and not args.infer:
            os.makedirs(hparams_['work_dir'], exist_ok=True)
            if mp_is_main_process:
                # Only the main process will save the config file atomically
                hparams_non_recursive = hparams_.copy()
                hparams_non_recursive['base_config'] = []
                write_yaml_atomic(ckpt_config_path, hparams_non_recursive)
    dump_hparams()

    hparams_['infer'] = args.infer
    if hparams_.get('exp_name') is None:
        hparams_['exp_name'] = args.exp_name

    if global_hparams:
        hparams.clear()
        hparams.update(hparams_)
        if hparams.get('exp_name') is None:
            hparams['exp_name'] = args.exp_name

    @rank_zero_only
    def print_out_hparams():
        global global_print_hparams
        if mp_is_main_process and print_hparams and global_print_hparams and global_hparams:
            print('| Hparams chains: ', config_chains)
            print('| Hparams: ')
            for i, (k, v) in enumerate(sorted(hparams_.items())):
                print(f"\033[0;33m{k}\033[0m: {v}, ", end="\n" if i % 5 == 4 else "")
            print("")
            global_print_hparams = False
    print_out_hparams()

    return hparams_

