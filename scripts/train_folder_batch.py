# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 06/12/2569 BE (06 December 2026 CE)
# 2. File     : train_folder_batch.py
# 3. Version  : 1.0
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
# 5. Location : DiffSinger\scripts\train_folder_batch.py
# 6. Changes  :
#    - v1.0: รองรับการลากโฟลเดอร์แบบเหมายกแฟ้ม (Batch Folder Train) สแกนไฟล์ config .yaml/.yml
#            ตรวจจับและแปลงพาธ /content/... หรือพาธที่ขาดให้เป็นตำแหน่งจริงบนเครื่องอัตโนมัติ
#            แสดงสรุปตำแหน่งจริงทั้งหมดก่อนส่งต่อให้ scripts/train.py เทรนเรียงทีละไฟล์
# ==============================================================================

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

DIFFSINGER_ROOT = Path(__file__).resolve().parent.parent
LINE_SEP = "-" * 84

IGNORE_YAML_NAMES = {
    "dsdict.yaml",
    "langloader.yaml",
    "merge_list.yaml",
    "base.yaml",
    "base_acoustic.yaml",
    "base_variance.yaml",
    "th-th.yaml",
    "en_us.yaml",
}


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand and cand.exists():
            return cand.resolve()
    return None


def _resolve_checkpoint_file(raw_val: str, extra_dirs: List[Path]) -> Optional[Path]:
    if not raw_val:
        return None
    p = Path(str(raw_val))
    if p.exists():
        return p.resolve()
    if not p.is_absolute() and (DIFFSINGER_ROOT / p).exists():
        return (DIFFSINGER_ROOT / p).resolve()

    fname = p.name
    candidates: List[Path] = []
    for d in extra_dirs:
        candidates.append(d / fname)
    ckpt_root = DIFFSINGER_ROOT / "checkpoints"
    if ckpt_root.is_dir():
        for found in ckpt_root.rglob(fname):
            if found.is_file():
                candidates.append(found)
    return _find_first_existing(candidates)


def _resolve_dict_file(raw_val: str, config_dir: Path) -> Optional[Path]:
    if not raw_val:
        return None
    p = Path(str(raw_val))
    if p.exists():
        return p.resolve()
    if not p.is_absolute() and (DIFFSINGER_ROOT / p).exists():
        return (DIFFSINGER_ROOT / p).resolve()

    fname = p.name
    dict_dir = DIFFSINGER_ROOT / "dictionaries"
    candidates = [
        config_dir / fname,
        dict_dir / fname,
    ]
    if fname.lower() in {"dictionary-custom.txt", "custom_dictionary.txt"}:
        candidates.extend([
            dict_dir / "custom_dictionary.txt",
            dict_dir / "thai_dict.txt",
            DIFFSINGER_ROOT / "checkpoints" / "pretrain" / "custom_dictionary.txt",
        ])
    return _find_first_existing(candidates)


def _infer_exp_name(cfg: dict, cfg_path: Path) -> str:
    work_dir_val = str(cfg.get("work_dir") or "").strip()
    if work_dir_val:
        leaf = Path(work_dir_val).name
        if leaf and leaf.lower() not in {"checkpoints", "model", "work_dir", "binary"}:
            return leaf
    stem = cfg_path.stem
    if stem.lower() == "config":
        parent = cfg_path.parent.name
        if parent.lower() == "binary":
            return cfg_path.parent.parent.name
        return parent
    return stem


def resolve_and_patch_config(cfg_path: Path) -> Tuple[Path, str, Dict[str, str], bool]:
    """ตรวจสอบและระบุตำแหน่งจริงของพาธทั้งหมดในไฟล์ config .yaml ก่อนเริ่มเทรน"""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"ไฟล์ {cfg_path.name} ไม่ใช่โครงสร้าง YAML dictionary ที่ถูกต้อง")

    cfg_dir = cfg_path.parent.resolve()
    exp_name = _infer_exp_name(cfg, cfg_path)
    changed = False
    summary: Dict[str, str] = {}

    # 1. work_dir
    work_raw = str(cfg.get("work_dir") or "").strip()
    work_p = Path(work_raw) if work_raw else None
    if not work_raw or work_raw.startswith("/content") or (work_p and not work_p.is_absolute()):
        resolved_work = (DIFFSINGER_ROOT / "checkpoints" / exp_name).resolve()
        resolved_work.mkdir(parents=True, exist_ok=True)
        cfg["work_dir"] = str(resolved_work)
        changed = True
    summary["work_dir"] = str(cfg.get("work_dir", ""))

    # 2. binary_data_dir
    bin_raw = str(cfg.get("binary_data_dir") or "").strip()
    bin_p = Path(bin_raw) if bin_raw else None
    if not bin_raw or bin_raw.startswith("/content") or not (bin_p and bin_p.exists()):
        resolved_bin = _find_first_existing([
            cfg_dir / "binary",
            DIFFSINGER_ROOT / "data" / exp_name / "binary",
            DIFFSINGER_ROOT / "checkpoints" / exp_name / "binary",
        ])
        if resolved_bin is not None:
            cfg["binary_data_dir"] = str(resolved_bin)
            changed = True
        elif bin_raw.startswith("/content"):
            fallback_bin = (DIFFSINGER_ROOT / "data" / exp_name / "binary").resolve()
            cfg["binary_data_dir"] = str(fallback_bin)
            changed = True
    summary["binary_data_dir"] = str(cfg.get("binary_data_dir", ""))

    # 3. finetune_ckpt_path
    ft_raw = str(cfg.get("finetune_ckpt_path") or "").strip()
    if ft_raw:
        resolved_ft = _resolve_checkpoint_file(
            ft_raw,
            [
                cfg_dir,
                DIFFSINGER_ROOT / "checkpoints" / "pretrain",
                DIFFSINGER_ROOT / "checkpoints" / "acoustic_pretrained",
                DIFFSINGER_ROOT / "checkpoints" / "variance_pretrained",
            ],
        )
        if resolved_ft is not None and str(resolved_ft) != ft_raw:
            cfg["finetune_ckpt_path"] = str(resolved_ft)
            changed = True
        summary["finetune_ckpt_path"] = str(cfg.get("finetune_ckpt_path", ""))

    # 4. pe_ckpt / hnsep_ckpt / vocoder_ckpt
    pe_raw = str(cfg.get("pe_ckpt") or "").strip()
    if pe_raw:
        resolved_pe = _resolve_checkpoint_file(
            pe_raw, [DIFFSINGER_ROOT / "checkpoints" / "rmvpe"]
        )
        if resolved_pe is not None and str(resolved_pe) != pe_raw:
            cfg["pe_ckpt"] = str(resolved_pe)
            changed = True
        summary["pe_ckpt"] = str(cfg.get("pe_ckpt", ""))

    hn_raw = str(cfg.get("hnsep_ckpt") or "").strip()
    if hn_raw:
        resolved_hn = _resolve_checkpoint_file(
            hn_raw, [DIFFSINGER_ROOT / "checkpoints" / "vr"]
        )
        if resolved_hn is not None and str(resolved_hn) != hn_raw:
            cfg["hnsep_ckpt"] = str(resolved_hn)
            changed = True

    voc_raw = str(cfg.get("vocoder_ckpt") or "").strip()
    if voc_raw:
        resolved_voc = _resolve_checkpoint_file(
            voc_raw,
            [
                DIFFSINGER_ROOT / "checkpoints" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02",
                DIFFSINGER_ROOT / "checkpoints" / "nsf_hifigan",
            ],
        )
        if resolved_voc is not None and str(resolved_voc) != voc_raw:
            cfg["vocoder_ckpt"] = str(resolved_voc)
            changed = True
        summary["vocoder_ckpt"] = str(cfg.get("vocoder_ckpt", ""))

    # 5. dictionaries
    dicts = cfg.get("dictionaries")
    if isinstance(dicts, dict):
        for lang, dpath in list(dicts.items()):
            resolved_dict = _resolve_dict_file(str(dpath), cfg_dir)
            if resolved_dict is not None and str(resolved_dict) != str(dpath):
                dicts[lang] = str(resolved_dict)
                changed = True
        summary["dictionaries"] = ", ".join(f"{k}={v}" for k, v in dicts.items())

    # 6. datasets[*].raw_data_dir
    datasets = cfg.get("datasets")
    if isinstance(datasets, list):
        resolved_raws = []
        for ds in datasets:
            if not isinstance(ds, dict):
                continue
            raw_d = str(ds.get("raw_data_dir") or "").strip()
            spk = str(ds.get("speaker") or "").strip()
            if raw_d and (raw_d.startswith("/content") or not Path(raw_d).exists()):
                cands = [
                    DIFFSINGER_ROOT / "data" / spk,
                    DIFFSINGER_ROOT / "checkpoints" / spk,
                    DIFFSINGER_ROOT / "data" / exp_name / "raw",
                ]
                if spk.lower() == "kochujang":
                    cands.append(DIFFSINGER_ROOT / "checkpoints" / "Kochujang New")
                found_raw = _find_first_existing(cands)
                if found_raw is not None:
                    ds["raw_data_dir"] = str(found_raw)
                    changed = True
            resolved_raws.append(f"{spk}:{ds.get('raw_data_dir', '')}")
        if resolved_raws:
            summary["datasets"] = " | ".join(resolved_raws)

    if changed:
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    return cfg_path, exp_name, summary, changed


def is_training_config(yaml_path: Path) -> bool:
    if yaml_path.name.lower() in IGNORE_YAML_NAMES:
        return False
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return False
        keys = set(data.keys())
        return bool(
            keys & {"binarizer_cls", "task_cls", "datasets", "binary_data_dir", "work_dir"}
        )
    except Exception:
        return False


def discover_configs(target: Path) -> List[Path]:
    if target.is_file():
        return [target.resolve()]

    # สแกนไฟล์ YAML ในโฟลเดอร์ที่ลากมา (รวมโฟลเดอร์ย่อยชั้นที่ 1 หากชั้นบนสุดไม่พบ)
    top_yamls = sorted(
        list(target.glob("*.yaml")) + list(target.glob("*.yml")),
        key=lambda p: p.name.lower(),
    )
    configs = [p.resolve() for p in top_yamls if is_training_config(p)]
    if not configs:
        sub_yamls = sorted(
            list(target.glob("*/*.yaml")) + list(target.glob("*/*.yml")),
            key=lambda p: str(p).lower(),
        )
        configs = [p.resolve() for p in sub_yamls if is_training_config(p)]

    # เรียงลำดับให้ Acoustic ขึ้นก่อน Variance (หรือเรียงตามชื่อ)
    def _sort_key(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        if "acoustic" in name:
            return (0, name)
        if "variance" in name:
            return (1, name)
        return (2, name)

    return sorted(configs, key=_sort_key)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if len(sys.argv) < 2:
        print("❌ [ERR] กรุณาระบุพาธไฟล์ Config หรือโฟลเดอร์ที่ต้องการเทรน")
        return 1

    target = Path(sys.argv[1].strip().strip('"').strip("'"))
    if not target.exists():
        print(f"❌ [ERR] ไม่พบโฟลเดอร์หรือไฟล์ปลายทาง: {target}")
        return 1

    configs = discover_configs(target)
    if not configs:
        print(f"⚠️ [WRN] ไม่พบไฟล์ config สำหรับเทรน (.yaml) ภายใน: {target}")
        return 1

    print(LINE_SEP)
    print(f"📂 [SCAN] พบไฟล์ Config สำหรับเทรนทั้งหมด {len(configs)} ไฟล์ ใน: {target}")
    print(LINE_SEP)

    prepared: List[Tuple[Path, str]] = []
    for idx, cfg_path in enumerate(configs, 1):
        resolved_path, exp_name, summary, changed = resolve_and_patch_config(cfg_path)
        tag = "อัปเดตพาธจริงแล้ว" if changed else "พาธจริงพร้อมใช้งาน"
        print(f"  [{idx}/{len(configs)}] 📄 {resolved_path.name} ({tag}) | Exp: {exp_name}")
        for k, v in summary.items():
            if v:
                print(f"          • {k}: {v}")
        prepared.append((resolved_path, exp_name))

    print(LINE_SEP)
    print(f"🚀 [START] กำลังเริ่มเทรนแบบเหมายกแฟ้มทีละรายการ ({len(prepared)} งาน)...")
    print(LINE_SEP)

    train_script = DIFFSINGER_ROOT / "scripts" / "train.py"
    overall_rc = 0
    for idx, (cfg_path, exp_name) in enumerate(prepared, 1):
        print(f"\n▶️ [JOB {idx}/{len(prepared)}] {cfg_path.name} (Exp: {exp_name})")
        print(LINE_SEP)
        cmd = [
            sys.executable,
            str(train_script),
            "--config",
            str(cfg_path),
            "--exp_name",
            exp_name,
        ]
        res = subprocess.run(cmd, cwd=str(DIFFSINGER_ROOT))
        if res.returncode != 0:
            print(f"❌ [ERR] งานที่ {idx} ({cfg_path.name}) หยุดทำงานด้วยรหัส {res.returncode}")
            overall_rc = res.returncode
            break
        print(f"✅ [DONE] งานที่ {idx} ({cfg_path.name}) เทรนเสร็จสมบูรณ์!")

    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
