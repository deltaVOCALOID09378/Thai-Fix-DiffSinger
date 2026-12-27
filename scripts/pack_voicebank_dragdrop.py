# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 08/12/2569 BE (08 December 2026 CE)
# 2. File     : pack_voicebank_dragdrop.py
# 3. Version  : 1.0.0
# 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & Gemini AI
# 5. Location : DiffSinger\scripts\pack_voicebank_dragdrop.py
# 6. Summary  :
#    - รับโฟลเดอร์/ไฟล์ที่ลากวางเข้ามา (รองรับทั้ง DiffSinger .ckpt/.onnx และ RVC .pth/.index)
#    - สแกนแยกประเภท Acoustic / Variance / Vocoder / Dictionary / Avatar / RVC อัตโนมัติ
#    - ให้ผู้ใช้ตั้งชื่อนักร้อง (ชื่องาน), ชื่อผู้สร้าง (Author) และตัวเลือกติดตั้งทันที
#    - แปลง .ckpt -> .onnx อัตโนมัติผ่าน DiffSinger\scripts\export.py (หากยังไม่ได้แปลง)
#    - ประกอบโครงสร้างคลังเสียง OpenUtau DiffSinger พร้อมใช้งาน (character.txt,
#      character.yaml, dsconfig.yaml, พจนานุกรม, รูปปก) + แพ็คเป็น .zip สำเร็จรูป
#    - ไม่ลบหรือย้ายไฟล์วัตถุดิบต้นฉบับ (Copy-only, 100% Non-Destructive)
# ==============================================================================

import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None

SCRIPT_PATH = Path(__file__).resolve()
if SCRIPT_PATH.parent.name.lower() == "scripts":
    DIFFSINGER_ROOT = SCRIPT_PATH.parent.parent
else:
    DIFFSINGER_ROOT = SCRIPT_PATH.parent

PROJECT_ROOT = DIFFSINGER_ROOT.parent
VOICEBANKS_OUT_ROOT = DIFFSINGER_ROOT / "Voicebanks_Ready"
RVC_WEIGHTS_DIR = PROJECT_ROOT / "assets" / "weights"
LINE_SEP = "=" * 78

ACOUSTIC_HINTS = ("acoustic", "mel", "fs2", "diff", "dsmain")
VARIANCE_HINTS = ("variance", "pitch", "dur", "duration", "f0", "energy", "breath", "var")
VOCODER_HINTS = ("hifigan", "vocoder", "nsf", "pc_nsf")


def sanitize_name(name: str, fallback: str = "MySinger") -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned if cleaned else fallback


def step_number(path: Path) -> int:
    m = re.search(r"_(\d+)\.ckpt$", path.name, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def classify_role(file_path: Path) -> str:
    """แยกบทบาทของไฟล์ .ckpt / .yaml / .onnx ว่าเป็น acoustic, variance หรือ vocoder"""
    rel_text = f"{file_path.parent.name}/{file_path.name}".lower()
    if any(k in rel_text for k in VOCODER_HINTS):
        return "vocoder"
    if any(k in rel_text for k in VARIANCE_HINTS):
        return "variance"
    if any(k in rel_text for k in ACOUSTIC_HINTS):
        return "acoustic"

    # ตรวจสอบเนื้อหา config.yaml ข้างเคียง (แม่นยำกว่าเดาจากชื่อไฟล์)
    cfg_candidate = file_path if file_path.suffix.lower() in (".yaml", ".yml") else file_path.parent / "config.yaml"
    if yaml and cfg_candidate.exists():
        try:
            with open(cfg_candidate, "r", encoding="utf-8", errors="ignore") as f:
                cfg = yaml.safe_load(f) or {}
            if isinstance(cfg, dict):
                task_cls = str(cfg.get("task_cls") or "").lower()
                if "variance" in task_cls:
                    return "variance"
                if "acoustic" in task_cls:
                    return "acoustic"
                if cfg.get("predict_dur") or cfg.get("predict_pitch"):
                    return "variance"
        except Exception:
            pass

    return "acoustic"


def scan_inputs(raw_paths: List[str]) -> Dict[str, List[Path]]:
    """สแกนไฟล์ทั้งหมดจากโฟลเดอร์/ไฟล์ที่ผู้ใช้ลากวางเข้ามา"""
    found: Dict[str, List[Path]] = {
        "acoustic_ckpt": [],
        "variance_ckpt": [],
        "acoustic_onnx": [],
        "variance_onnx": [],
        "vocoder_onnx": [],
        "rvc_pth": [],
        "rvc_index": [],
        "dictionaries": [],
        "avatars": [],
        "configs": [],
        "emb_files": [],
    }

    all_files: List[Path] = []
    for raw in raw_paths:
        p = Path(raw.strip().strip('"').strip("'")).resolve()
        if not p.exists():
            print(f"[WARN] ข้ามพาธที่ไม่พบ: {p}")
            continue
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                # ข้ามโฟลเดอร์ระบบ/แคช
                dirs[:] = [d for d in dirs if d.lower() not in ("__pycache__", ".git", "temp", "logs")]
                for fn in files:
                    all_files.append(Path(root) / fn)
        elif p.is_file():
            all_files.append(p)

    for fp in all_files:
        ext = fp.suffix.lower()
        name_l = fp.name.lower()

        if ext == ".ckpt":
            role = classify_role(fp)
            if role == "variance":
                found["variance_ckpt"].append(fp)
            else:
                found["acoustic_ckpt"].append(fp)
        elif ext == ".onnx":
            if any(k in name_l for k in VOCODER_HINTS):
                found["vocoder_onnx"].append(fp)
            elif any(k in name_l for k in ("dur", "pitch", "variance")):
                found["variance_onnx"].append(fp)
            else:
                found["acoustic_onnx"].append(fp)
        elif ext == ".pth":
            # ข้าม G_*.pth / D_*.pth ที่เป็น checkpoint ระหว่างเทรน RVC
            if not re.match(r"^[gd]_\d+\.pth$", name_l):
                found["rvc_pth"].append(fp)
        elif ext == ".index":
            found["rvc_index"].append(fp)
        elif ext == ".emb":
            found["emb_files"].append(fp)
        elif ext in (".png", ".jpg", ".jpeg", ".bmp"):
            found["avatars"].append(fp)
        elif ext == ".txt" and ("dict" in name_l or "phoneme" in name_l):
            found["dictionaries"].append(fp)
        elif ext in (".yaml", ".yml"):
            if "dsdict" in name_l:
                found["dictionaries"].append(fp)
            elif name_l not in ("character.yaml", "dsconfig.yaml"):
                found["configs"].append(fp)

    # เรียง .ckpt ให้ตัวที่ step สูงสุดอยู่ท้ายสุด (ใหม่สุด)
    found["acoustic_ckpt"].sort(key=lambda p: (step_number(p), p.stat().st_mtime))
    found["variance_ckpt"].sort(key=lambda p: (step_number(p), p.stat().st_mtime))
    found["rvc_pth"].sort(key=lambda p: p.stat().st_mtime)
    found["rvc_index"].sort(key=lambda p: p.stat().st_mtime)
    return found


def guess_default_name(raw_paths: List[str], found: Dict[str, List[Path]]) -> str:
    ignore = {
        "acoustic", "variance", "model", "checkpoints", "trained_checkpoints",
        "trained_models_by_singer", "weights", "logs", "output", "artifacts",
    }
    for raw in raw_paths:
        p = Path(raw.strip().strip('"').strip("'")).resolve()
        candidate = p.name if p.is_dir() else p.stem
        if candidate.lower() not in ignore:
            return sanitize_name(candidate)
        if p.parent.name.lower() not in ignore:
            return sanitize_name(p.parent.name)
    if found["rvc_pth"]:
        return sanitize_name(found["rvc_pth"][-1].stem)
    return "DeltaSinger_v1"


def run_onnx_export(kind: str, ckpt_file: Path, out_dir: Path) -> bool:
    """เรียก DiffSinger/scripts/export.py เพื่อแปลง .ckpt -> .onnx อย่างปลอดภัย"""
    export_script = DIFFSINGER_ROOT / "scripts" / "export.py"
    if not export_script.exists():
        print(f"[WARN] ไม่พบ {export_script} — ข้ามการแปลง ONNX อัตโนมัติ")
        return False

    # เตรียมโฟลเดอร์ exp ชั่วคราวใต้ DiffSinger/checkpoints/ เพื่อให้ export.py หาเจอ 100%
    tmp_exp_name = f"_pack_tmp_{kind}"
    tmp_exp_dir = DIFFSINGER_ROOT / "checkpoints" / tmp_exp_name
    if tmp_exp_dir.exists():
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)
    tmp_exp_dir.mkdir(parents=True, exist_ok=True)

    try:
        shutil.copy2(ckpt_file, tmp_exp_dir / ckpt_file.name)
        cfg_src = ckpt_file.parent / "config.yaml"
        if cfg_src.exists():
            shutil.copy2(cfg_src, tmp_exp_dir / "config.yaml")
        else:
            # หา config .yaml ในโฟลเดอร์แม่หรือ DiffSinger/configs
            fallback_cfg = DIFFSINGER_ROOT / "configs" / f"{kind}.yaml"
            if fallback_cfg.exists():
                shutil.copy2(fallback_cfg, tmp_exp_dir / "config.yaml")

        cmd = [
            sys.executable,
            str(export_script),
            kind,
            "--exp",
            tmp_exp_name,
            "--out",
            str(out_dir),
        ]
        steps = step_number(ckpt_file)
        if steps > 0:
            cmd.extend(["--ckpt", str(steps)])

        print(f"[EXPORT] กำลังแปลง {kind.upper()} ({ckpt_file.name}) -> ONNX ...")
        proc = subprocess.run(cmd, cwd=str(DIFFSINGER_ROOT))
        return proc.returncode == 0
    except Exception as exc:
        print(f"[WARN] แปลง {kind} เป็น ONNX ไม่สำเร็จ: {exc}")
        return False
    finally:
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)


def find_default_dictionary() -> Optional[Path]:
    dict_dir = DIFFSINGER_ROOT / "dictionaries"
    for name in ("thai_dict.txt", "custom_dictionary.txt", "dictionary.txt", "arpasing_dict.txt"):
        p = dict_dir / name
        if p.exists():
            return p
    return None


def find_default_vocoder_onnx() -> Optional[Path]:
    search_roots = [
        DIFFSINGER_ROOT / "checkpoints",
        DIFFSINGER_ROOT / "artifacts",
        DIFFSINGER_ROOT / "pretrain",
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.onnx"):
            if any(k in p.name.lower() for k in VOCODER_HINTS):
                return p
    return None


def write_openutau_metadata(
    vb_dir: Path,
    singer_name: str,
    author_name: str,
    phonemizer: str,
    avatar_filename: Optional[str],
    dict_filename: str,
    acoustic_onnx_name: Optional[str],
    vocoder_onnx_name: Optional[str],
    emb_files: List[str],
    source_cfg: Optional[dict],
) -> None:
    """สร้าง character.txt, character.yaml และ dsconfig.yaml มาตรฐาน OpenUtau"""
    char_txt_lines = [
        f"name={singer_name}",
        f"author={author_name}",
    ]
    if avatar_filename:
        char_txt_lines.append(f"image={avatar_filename}")
    (vb_dir / "character.txt").write_text("\n".join(char_txt_lines) + "\n", encoding="utf-8")

    char_yaml = {
        "name": singer_name,
        "author": author_name,
        "voice": singer_name,
        "text_file": "character.txt",
        "default_phonemizer": phonemizer,
    }
    if avatar_filename:
        char_yaml["image"] = avatar_filename
        char_yaml["portrait"] = avatar_filename
        char_yaml["portrait_opacity"] = 0.8

    if yaml:
        with open(vb_dir / "character.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(char_yaml, f, allow_unicode=True, sort_keys=False)
    else:
        lines = [f"{k}: {v}" for k, v in char_yaml.items()]
        (vb_dir / "character.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # สร้าง dsconfig.yaml เฉพาะกรณีที่ export.py ยังไม่ได้สร้างให้
    dsconfig_path = vb_dir / "dsconfig.yaml"
    if not dsconfig_path.exists():
        cfg = source_cfg or {}
        dsconfig = {
            "phonemes": dict_filename,
            "acoustic": acoustic_onnx_name or "acoustic.onnx",
            "vocoder": vocoder_onnx_name or "nsf_hifigan",
            "sample_rate": int(cfg.get("audio_sample_rate", 44100)),
            "hop_size": int(cfg.get("hop_size", 512)),
            "win_size": int(cfg.get("win_size", 2048)),
            "fft_size": int(cfg.get("fft_size", 2048)),
            "num_mel_bins": int(cfg.get("audio_num_mel_bins", 128)),
            "hidden_size": int(cfg.get("hidden_size", 256)),
            "use_spk_id": bool(cfg.get("use_spk_id", len(emb_files) > 0)),
        }
        if emb_files:
            dsconfig["speakers"] = emb_files
        if yaml:
            with open(dsconfig_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(dsconfig, f, allow_unicode=True, sort_keys=False)
        else:
            lines = [f"{k}: {v}" for k, v in dsconfig.items()]
            dsconfig_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def zip_directory(src_dir: Path, zip_path: Path, wrap_root_folder: bool = True) -> None:
    """บีบอัดโฟลเดอร์คลังเสียงเป็นไฟล์ .zip พร้อมติดตั้งทันที"""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(src_dir.parent if wrap_root_folder else src_dir)
                zf.write(file_path, arcname=str(rel).replace("\\", "/"))


def main() -> int:
    if len(sys.argv) < 2:
        print("[ERROR] กรุณาลากโฟลเดอร์ไฟล์เทรนมาวางบน Pack_Voicebank_DragDrop.bat")
        return 1

    raw_inputs = sys.argv[1:]
    print(LINE_SEP)
    print("  [1/5] กำลังสแกนโฟลเดอร์และไฟล์ที่ลากเข้ามา...")
    print(LINE_SEP)
    found = scan_inputs(raw_inputs)

    has_ds = bool(
        found["acoustic_ckpt"]
        or found["variance_ckpt"]
        or found["acoustic_onnx"]
        or found["variance_onnx"]
    )
    has_rvc = bool(found["rvc_pth"])

    print(f"  - DiffSinger Acoustic (.ckpt) : {len(found['acoustic_ckpt'])} ไฟล์")
    print(f"  - DiffSinger Variance (.ckpt) : {len(found['variance_ckpt'])} ไฟล์")
    print(f"  - DiffSinger Acoustic (.onnx) : {len(found['acoustic_onnx'])} ไฟล์")
    print(f"  - DiffSinger Variance (.onnx) : {len(found['variance_onnx'])} ไฟล์")
    print(f"  - Vocoder (.onnx)             : {len(found['vocoder_onnx'])} ไฟล์")
    print(f"  - RVC Voice Model (.pth)      : {len(found['rvc_pth'])} ไฟล์")
    print(f"  - RVC Index (.index)          : {len(found['rvc_index'])} ไฟล์")
    print(f"  - Dictionary / Avatar         : {len(found['dictionaries'])} / {len(found['avatars'])} ไฟล์")

    if not has_ds and not has_rvc:
        print("\n[ERROR] ไม่พบไฟล์โมเดลที่เทรนแล้ว (.ckpt, .onnx หรือ .pth) ในโฟลเดอร์ที่ลากเข้ามา")
        return 1

    # ขั้นที่ 2: ให้ผู้ใช้ตั้งชื่อนักร้อง / ชื่องาน และชื่อผู้สร้าง
    print("\n" + LINE_SEP)
    print("  [2/5] ตั้งชื่อคลังเสียงและรายละเอียดงาน (กด Enter เพื่อใช้ค่าแนะนำ)")
    print(LINE_SEP)
    default_name = guess_default_name(raw_inputs, found)
    try:
        user_name = input(f"  ตั้งชื่อนักร้อง / ชื่องาน [{default_name}]: ").strip()
    except EOFError:
        user_name = ""
    singer_name = sanitize_name(user_name or default_name, default_name)

    try:
        author_in = input("  ชื่อผู้สร้าง / ค่าย [DELTA SYNTH]: ").strip()
    except EOFError:
        author_in = ""
    author_name = author_in if author_in else "DELTA SYNTH"

    phonemizer = "OpenUtau.Core.DiffSinger.DiffSingerPhonemizer"
    if has_ds:
        print("  เลือก Phonemizer เริ่มต้นสำหรับ OpenUtau:")
        print("    [1] DiffSingerPhonemizer มาตรฐาน (แนะนำ / ใช้ได้กับทุกภาษา)")
        print("    [2] DiffSingerThaiPhonemizer (สำหรับพจนานุกรมภาษาไทย DELTA SYNTH)")
        try:
            ph_choice = input("  เลือก [1]: ").strip()
        except EOFError:
            ph_choice = "1"
        if ph_choice == "2":
            phonemizer = "OpenUtau.Core.DiffSinger.DiffSingerThaiPhonemizer"

    install_rvc_now = False
    if has_rvc:
        try:
            ans = input("  พบไฟล์ RVC (.pth) — ต้องการคัดลอกเข้า assets\\weights\\ เพื่อใช้ทันทีไหม? [Y/n]: ").strip().lower()
        except EOFError:
            ans = "y"
        install_rvc_now = ans in ("", "y", "yes")

    VOICEBANKS_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    created_outputs: List[Path] = []

    # ขั้นที่ 3 & 4: แพ็คฝั่ง DiffSinger OpenUtau Voicebank
    if has_ds:
        print("\n" + LINE_SEP)
        print(f"  [3/5] กำลังเตรียมและแปลงไฟล์ DiffSinger สำหรับ '{singer_name}'...")
        print(LINE_SEP)
        vb_dir = VOICEBANKS_OUT_ROOT / singer_name
        vb_dir.mkdir(parents=True, exist_ok=True)

        source_cfg: Optional[dict] = None
        if yaml:
            cfg_candidates = []
            if found["acoustic_ckpt"]:
                cfg_candidates.append(found["acoustic_ckpt"][-1].parent / "config.yaml")
            if found["variance_ckpt"]:
                cfg_candidates.append(found["variance_ckpt"][-1].parent / "config.yaml")
            cfg_candidates.extend(found["configs"])
            for cp in cfg_candidates:
                if cp.exists():
                    try:
                        source_cfg = yaml.safe_load(cp.read_text(encoding="utf-8", errors="ignore"))
                        break
                    except Exception:
                        pass

        # 3.1 Acoustic: ถ้ามี .onnx แล้วใช้เลย ถ้ามี .ckpt ให้แปลงเป็น .onnx
        acoustic_onnx_name: Optional[str] = None
        if found["acoustic_onnx"]:
            src = found["acoustic_onnx"][-1]
            dst = vb_dir / "acoustic.onnx"
            shutil.copy2(src, dst)
            acoustic_onnx_name = dst.name
            print(f"  [OK] ใช้ไฟล์ Acoustic ONNX ที่มีอยู่แล้ว: {src.name}")
        elif found["acoustic_ckpt"]:
            latest_ac = found["acoustic_ckpt"][-1]
            ok = run_onnx_export("acoustic", latest_ac, vb_dir)
            if ok:
                onnx_list = list(vb_dir.glob("*acoustic*.onnx")) or list(vb_dir.glob("*.onnx"))
                acoustic_onnx_name = onnx_list[0].name if onnx_list else "acoustic.onnx"
            else:
                # สำรอง .ckpt ไว้ในโฟลเดอร์ย่อยเพื่อให้ไม่สูญหายและนำไปแปลงต่อได้
                raw_dir = vb_dir / "_raw_checkpoints"
                raw_dir.mkdir(exist_ok=True)
                shutil.copy2(latest_ac, raw_dir / f"{singer_name}_acoustic.ckpt")
                print("  [INFO] สำรองไฟล์ Acoustic .ckpt ไว้ใน _raw_checkpoints แล้ว")

        # 3.2 Variance: ถ้ามี .onnx แล้วใช้เลย ถ้ามี .ckpt ให้แปลงเป็น .onnx
        if found["variance_onnx"]:
            for src in found["variance_onnx"]:
                shutil.copy2(src, vb_dir / src.name)
                print(f"  [OK] ใช้ไฟล์ Variance ONNX ที่มีอยู่แล้ว: {src.name}")
        elif found["variance_ckpt"]:
            latest_var = found["variance_ckpt"][-1]
            ok = run_onnx_export("variance", latest_var, vb_dir)
            if not ok:
                raw_dir = vb_dir / "_raw_checkpoints"
                raw_dir.mkdir(exist_ok=True)
                shutil.copy2(latest_var, raw_dir / f"{singer_name}_variance.ckpt")
                print("  [INFO] สำรองไฟล์ Variance .ckpt ไว้ใน _raw_checkpoints แล้ว")

        # 3.3 คัดลอก .emb, พจนานุกรม, Vocoder, รูปโปรไฟล์
        emb_names: List[str] = []
        for emb in found["emb_files"]:
            shutil.copy2(emb, vb_dir / emb.name)
            emb_names.append(emb.name)

        dict_filename = "dictionary.txt"
        if found["dictionaries"]:
            for dfile in found["dictionaries"]:
                shutil.copy2(dfile, vb_dir / dfile.name)
            dict_filename = found["dictionaries"][0].name
        else:
            def_dict = find_default_dictionary()
            if def_dict:
                shutil.copy2(def_dict, vb_dir / def_dict.name)
                dict_filename = def_dict.name
                print(f"  [OK] ดึงพจนานุกรมเริ่มต้นมาใส่อัตโนมัติ: {def_dict.name}")

        vocoder_onnx_name: Optional[str] = None
        voc_src = found["vocoder_onnx"][-1] if found["vocoder_onnx"] else find_default_vocoder_onnx()
        if voc_src and voc_src.exists():
            shutil.copy2(voc_src, vb_dir / voc_src.name)
            vocoder_onnx_name = voc_src.name
            print(f"  [OK] แนบไฟล์ Vocoder: {voc_src.name}")

        avatar_filename: Optional[str] = None
        if found["avatars"]:
            av = found["avatars"][0]
            avatar_filename = f"avatar{av.suffix.lower()}"
            shutil.copy2(av, vb_dir / avatar_filename)
            print(f"  [OK] แนบรูปปกนักร้อง: {av.name} -> {avatar_filename}")

        write_openutau_metadata(
            vb_dir=vb_dir,
            singer_name=singer_name,
            author_name=author_name,
            phonemizer=phonemizer,
            avatar_filename=avatar_filename,
            dict_filename=dict_filename,
            acoustic_onnx_name=acoustic_onnx_name,
            vocoder_onnx_name=vocoder_onnx_name,
            emb_files=emb_names,
            source_cfg=source_cfg,
        )

        # 3.4 แพ็คเป็น .zip สำหรับลากติดตั้งใน OpenUtau ทันที
        zip_out = VOICEBANKS_OUT_ROOT / f"{singer_name}_OpenUtau_Voicebank.zip"
        print(f"\n  [4/5] กำลังแพ็คเป็นคลังเสียงสำเร็จรูป: {zip_out.name} ...")
        zip_directory(vb_dir, zip_out, wrap_root_folder=True)
        created_outputs.append(vb_dir)
        created_outputs.append(zip_out)

    # ขั้นที่ 4B: แพ็คฝั่ง RVC (.pth + .index) หากมีอยู่ในโฟลเดอร์ที่ลากมา
    if has_rvc:
        rvc_pack_dir = VOICEBANKS_OUT_ROOT / f"{singer_name}_RVC"
        rvc_pack_dir.mkdir(parents=True, exist_ok=True)
        latest_pth = found["rvc_pth"][-1]
        renamed_pth = rvc_pack_dir / f"{singer_name}.pth"
        shutil.copy2(latest_pth, renamed_pth)

        if found["rvc_index"]:
            latest_idx = found["rvc_index"][-1]
            shutil.copy2(latest_idx, rvc_pack_dir / f"{singer_name}.index")

        if found["avatars"]:
            av = found["avatars"][0]
            shutil.copy2(av, rvc_pack_dir / f"{singer_name}{av.suffix.lower()}")

        readme_txt = (
            f"RVC Voice Model Pack: {singer_name}\n"
            f"Author: {author_name}\n"
            f"วิธีใช้งาน:\n"
            f"1. วางไฟล์ {singer_name}.pth ลงใน Thai_RVC_WebUI_v.1.1\\assets\\weights\\\n"
            f"2. เปิด Start-The-Program.bat -> กด Refresh -> เลือก {singer_name}.pth\n"
            f"3. (ถ้ามี) เลือกไฟล์ {singer_name}.index ในช่อง Index เพื่อความคมชัดของโทนเสียง\n"
        )
        (rvc_pack_dir / "README_HowToUse.txt").write_text(readme_txt, encoding="utf-8")

        rvc_zip = VOICEBANKS_OUT_ROOT / f"{singer_name}_RVC_Model_Pack.zip"
        zip_directory(rvc_pack_dir, rvc_zip, wrap_root_folder=True)
        created_outputs.append(rvc_pack_dir)
        created_outputs.append(rvc_zip)

        if install_rvc_now:
            RVC_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            target_w = RVC_WEIGHTS_DIR / f"{singer_name}.pth"
            shutil.copy2(latest_pth, target_w)
            print(f"  [OK] ติดตั้งโมเดล RVC พร้อมใช้ทันทีที่: {target_w}")

    # ขั้นที่ 5: สรุปผลและเปิดโฟลเดอร์ผลลัพธ์
    print("\n" + LINE_SEP)
    print("  [5/5] เสร็จสมบูรณ์! รายการไฟล์คลังเสียงพร้อมใช้งาน:")
    print(LINE_SEP)
    for out_p in created_outputs:
        print(f"  -> {out_p}")
    print("\n  วิธีนำไปใช้ทันที:")
    if has_ds:
        print(f"  - OpenUtau: ลากไฟล์ {singer_name}_OpenUtau_Voicebank.zip ไปวางบนหน้าต่าง OpenUtau ได้เลย")
    if has_rvc:
        print(f"  - RVC WebUI: เปิด Start-The-Program.bat แล้วเลือก {singer_name}.pth ในหน้า Inference")
    print(LINE_SEP)

    if sys.platform == "win32":
        try:
            os.startfile(str(VOICEBANKS_OUT_ROOT))
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
