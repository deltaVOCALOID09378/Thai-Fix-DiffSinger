#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DELTA SYNTH — OpenUtau 3-Language DiffSinger Voicebank Packager (.zip)
ประกอบและแพ็กโฟลเดอร์ OpenUtau Voicebank (.zip) จากไฟล์ ONNX ที่ส่งออกจาก export_onnx.py
รองรับ 3 ภาษา: ไทย (PRINTmov) + อังกฤษ (ARPAbet) + ญี่ปุ่น (Clean ไม่มี prefix ja/)
ใช้งานได้ทั้งบน Windows 11 PC และ Google Colab

ตัวอย่างการใช้งาน:
  1) อัตโนมัติ (ดึงไฟล์จาก artifacts/onnx_export และสร้าง Kochujang_OpenUtau_3Lang.zip):
     python pack_openutau_voicebank.py

  2) ระบุชื่อนักร้อง โฟลเดอร์ ONNX และรูปโปรไฟล์เอง:
     python pack_openutau_voicebank.py --singer-name Kochujang --onnx-dir artifacts/onnx_export --icon icon.png

  3) ระบุไฟล์ Vocoder (nsf_hifigan.onnx) เพิ่มเติมเข้าไปในแพ็กเกจ:
     python pack_openutau_voicebank.py --vocoder-onnx artifacts/nsf_hifigan/nsf_hifigan.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def configure_console_utf8() -> None:
    """ป้องกัน UnicodeEncodeError บน Windows Command Prompt / PowerShell (cp874/cp1252)"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


DEFAULT_DICTIONARIES = [
    ("th", "thai_dict.txt"),
    ("en", "arpasing_dict.txt"),
    ("ja", "japanese_dict.txt"),
]

EXTRA_PHONEMES = ["SP", "AP", "pau", "sil", "br"]

DEFAULT_PHONEMIZER = "OpenUtau.Core.DiffSinger.DiffSingerPhonemizer"


class Logger:
    def __init__(self) -> None:
        self.t0 = time.time()

    def info(self, tag: str, msg: str) -> None:
        elapsed = time.time() - self.t0
        print(f"[{elapsed:7.1f}s] {tag:<11} {msg}", flush=True)


def find_diffsinger_root(explicit_root: Optional[str]) -> Optional[Path]:
    """ค้นหาโฟลเดอร์รากของ DiffSinger (ถ้าไม่พบยังสามารถทำงานได้หากระบุ --onnx-dir โดยตรง)"""
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser().resolve())

    script_dir = Path(__file__).resolve().parent
    candidates.extend([
        script_dir,
        script_dir.parent,
        Path.cwd().resolve(),
        Path("/content/DiffSinger"),
        Path("/content/drive/Othercomputers/Windows 11 Pro Computer/Thai-Fix-DiffSinger"),
        Path(r"E:\Thai_RVC_WebUI_v.1.1\DiffSinger"),
    ])

    seen = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if (cand / "scripts" / "export.py").is_file() or (cand / "dictionaries").is_dir():
            return cand
    return None


def find_onnx_dir(explicit_onnx_dir: Optional[str], root_dir: Optional[Path]) -> Path:
    """ค้นหาโฟลเดอร์ที่มีไฟล์ .onnx ที่ส่งออกไว้แล้ว"""
    candidates: List[Path] = []
    if explicit_onnx_dir:
        p = Path(explicit_onnx_dir).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"ไม่พบโฟลเดอร์ --onnx-dir ที่ระบุ: {p}")
        return p

    if root_dir is not None:
        candidates.extend([
            root_dir / "artifacts" / "onnx_export",
            root_dir / "artifacts",
        ])
    candidates.append(Path.cwd().resolve() / "artifacts" / "onnx_export")

    for cand in candidates:
        if cand.is_dir() and any(cand.rglob("*.onnx")):
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "ไม่พบโฟลเดอร์ที่มีไฟล์ .onnx\n"
        f"ตำแหน่งที่ตรวจสอบแล้ว:\n  - {searched}\n"
        "กรุณารัน export_onnx.py ก่อน หรือระบุตำแหน่งด้วย --onnx-dir <path>"
    )


def classify_onnx_files(onnx_dir: Path) -> Dict[str, List[Path]]:
    """แยกประเภทไฟล์ .onnx ที่พบออกเป็น acoustic, variance, vocoder"""
    buckets: Dict[str, List[Path]] = {
        "acoustic": [],
        "variance": [],
        "vocoder": [],
    }
    variance_keywords = ("variance", "dur", "pitch", "linguistic", "energy", "breathiness", "tension", "voicing")
    vocoder_keywords = ("hifigan", "vocoder", "nsf_hifigan", "hnsep")

    for fpath in sorted(onnx_dir.rglob("*.onnx")):
        rel_lower = fpath.relative_to(onnx_dir).as_posix().lower()
        name_lower = fpath.name.lower()

        if any(k in name_lower or k in rel_lower for k in vocoder_keywords):
            buckets["vocoder"].append(fpath)
        elif any(k in name_lower or k in rel_lower for k in variance_keywords):
            buckets["variance"].append(fpath)
        else:
            buckets["acoustic"].append(fpath)

    return buckets


def collect_trilingual_dictionaries(
    onnx_dir: Path,
    root_dir: Optional[Path],
    extra_dict_dir: Optional[str],
    vb_dir: Path,
    log: Logger,
) -> Tuple[List[Tuple[str, Path]], Optional[Path]]:
    """รวบรวมพจนานุกรม 3 ภาษา (TH/EN/JA) และสร้าง dictionary.txt รวมสำหรับ OpenUtau"""
    search_dirs: List[Path] = []
    if extra_dict_dir:
        search_dirs.append(Path(extra_dict_dir).expanduser().resolve())
    search_dirs.extend([
        onnx_dir / "dictionaries",
        onnx_dir,
    ])
    if root_dir is not None:
        search_dirs.append(root_dir / "dictionaries")
    search_dirs.append(Path(__file__).resolve().parent / "dictionaries")
    search_dirs.append(Path(__file__).resolve().parent)

    copied_dicts: List[Tuple[str, Path]] = []
    for lang_code, fname in DEFAULT_DICTIONARIES:
        found: Optional[Path] = None
        for d in search_dirs:
            cand = d / fname
            if cand.is_file():
                found = cand
                break
        if found is not None:
            dst = vb_dir / fname
            shutil.copy2(found, dst)
            copied_dicts.append((lang_code, dst))
        else:
            log.info("[WARN]", f"ไม่พบพจนานุกรม {fname} ({lang_code})")

    # ถ้ามี dictionary.txt ที่ exporter สร้างไว้แล้ว ให้คงไว้ มิฉะนั้นรวมจาก 3 ภาษาให้ครบ
    merged_dict_path = vb_dir / "dictionary.txt"
    existing_dict = next(
        (p for p in [onnx_dir / "dictionary.txt", onnx_dir / "acoustic" / "dictionary.txt"] if p.is_file()),
        None,
    )
    if existing_dict is not None:
        shutil.copy2(existing_dict, merged_dict_path)
        log.info("[DICT]", f"คัดลอก dictionary.txt เดิมจาก {existing_dict.name}")
    elif copied_dicts:
        seen_lines = set()
        merged_lines: List[str] = []
        for _, dpath in copied_dicts:
            for raw_line in dpath.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line not in seen_lines:
                    seen_lines.add(line)
                    merged_lines.append(line)
        merged_dict_path.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")
        log.info("[DICT]", f"รวมพจนานุกรม 3 ภาษาเป็น dictionary.txt ({len(merged_lines):,} รายการ)")
    else:
        merged_dict_path = None

    return copied_dicts, merged_dict_path


def write_langloader_yaml(vb_dir: Path, copied_dicts: List[Tuple[str, Path]]) -> None:
    """สร้างไฟล์ langloader.yaml สำหรับอ้างอิงพจนานุกรม 3 ภาษาในระบบ DELTA SYNTH"""
    lines = ["# DELTA SYNTH 3-Language Configuration (TH PRINTmov + EN ARPAbet + Clean JP)", "dictionaries:"]
    for lang_code, dpath in copied_dicts:
        lines.append(f"  {lang_code}: {dpath.name}")
    lines.append("extra_phonemes:")
    for ph in EXTRA_PHONEMES:
        lines.append(f"- {ph}")
    (vb_dir / "langloader.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_dsconfig(
    onnx_dir: Path,
    vb_dir: Path,
    acoustic_onnx_name: str,
    vocoder_rel_path: Optional[str],
    has_merged_dict: bool,
    log: Logger,
) -> None:
    """ตรวจสอบ/อัปเดต dsconfig.yaml ให้พาธภายในตรงกับโครงสร้าง Voicebank ของ OpenUtau"""
    src_dsconfig = next(
        (p for p in [onnx_dir / "dsconfig.yaml", onnx_dir / "acoustic" / "dsconfig.yaml"] if p.is_file()),
        None,
    )
    dst_dsconfig = vb_dir / "dsconfig.yaml"

    if src_dsconfig is not None:
        raw_text = src_dsconfig.read_text(encoding="utf-8", errors="replace")
        updated_lines: List[str] = []
        has_acoustic_key = False
        has_vocoder_key = False
        has_phonemes_key = False

        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("acoustic:"):
                updated_lines.append(f"acoustic: {acoustic_onnx_name}")
                has_acoustic_key = True
            elif stripped.startswith("vocoder:"):
                if vocoder_rel_path:
                    updated_lines.append(f"vocoder: {vocoder_rel_path}")
                else:
                    updated_lines.append(line)
                has_vocoder_key = True
            elif stripped.startswith("phonemes:"):
                existing_val = stripped.split(":", 1)[1].strip()
                if has_merged_dict and not existing_val.lower().endswith(".json") and "phonemes" not in existing_val.lower():
                    updated_lines.append("phonemes: dictionary.txt")
                else:
                    updated_lines.append(line)
                has_phonemes_key = True
            else:
                updated_lines.append(line)

        if not has_acoustic_key:
            updated_lines.append(f"acoustic: {acoustic_onnx_name}")
        if not has_vocoder_key:
            updated_lines.append(f"vocoder: {vocoder_rel_path or 'nsf_hifigan.onnx'}")
        if not has_phonemes_key and has_merged_dict:
            updated_lines.append("phonemes: dictionary.txt")

        dst_dsconfig.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        log.info("[CONFIG]", f"อัปเดต dsconfig.yaml จากต้นฉบับ ({src_dsconfig.name}) เรียบร้อย")
        return

    # กรณีไม่มี dsconfig.yaml ต้นฉบับ ให้สร้างค่ามาตรฐาน 44.1kHz DiffSinger
    default_cfg = [
        "phonemes: dictionary.txt",
        f"acoustic: {acoustic_onnx_name}",
        f"vocoder: {vocoder_rel_path or 'nsf_hifigan.onnx'}",
        "sample_rate: 44100",
        "hop_size: 512",
        "win_size: 2048",
        "fft_size: 2048",
        "num_mel_bins: 128",
        "mel_fmin: 40",
        "mel_fmax: 16000",
        "hidden_size: 256",
        "use_spk_id: false",
        "use_energy_embed: false",
        "use_breathiness_embed: false",
        "use_key_shift_embed: false",
        "use_speed_embed: false",
        "use_tension_embed: false",
        "use_voicing_embed: false",
    ]
    dst_dsconfig.write_text("\n".join(default_cfg) + "\n", encoding="utf-8")
    log.info("[CONFIG]", "สร้าง dsconfig.yaml มาตรฐาน (44.1kHz) เรียบร้อย")


def write_character_files(
    vb_dir: Path,
    singer_name: str,
    author: str,
    web: str,
    version: str,
    phonemizer: str,
    icon_src: Optional[str],
    sample_src: Optional[str],
    log: Logger,
) -> None:
    """สร้างไฟล์ character.txt และ character.yaml มาตรฐาน OpenUtau DiffSinger"""
    icon_name = ""
    if icon_src:
        ip = Path(icon_src).expanduser().resolve()
        if ip.is_file():
            icon_name = ip.name
            shutil.copy2(ip, vb_dir / icon_name)
            log.info("[ASSET]", f"เพิ่มรูปโปรไฟล์นักร้อง: {icon_name}")
        else:
            log.info("[WARN]", f"ไม่พบไฟล์รูปภาพ --icon: {ip}")

    sample_name = ""
    if sample_src:
        sp = Path(sample_src).expanduser().resolve()
        if sp.is_file():
            sample_name = sp.name
            shutil.copy2(sp, vb_dir / sample_name)
            log.info("[ASSET]", f"เพิ่มไฟล์เสียงตัวอย่าง: {sample_name}")
        else:
            log.info("[WARN]", f"ไม่พบไฟล์เสียงตัวอย่าง --sample: {sp}")

    char_txt_lines = [
        f"name={singer_name}",
        f"author={author}",
        f"web={web}",
        f"version={version}",
        f"image={icon_name}",
        f"sample={sample_name}",
    ]
    (vb_dir / "character.txt").write_text("\n".join(char_txt_lines) + "\n", encoding="utf-8")

    char_yaml_lines = [
        "singer_type: diffsinger",
        f"default_phonemizer: {phonemizer}",
        "text_file_encoding: utf-8",
        "portrait_opacity: 0.67",
    ]
    (vb_dir / "character.yaml").write_text("\n".join(char_yaml_lines) + "\n", encoding="utf-8")
    log.info("[META]", f"สร้าง character.txt และ character.yaml สำหรับ '{singer_name}' เรียบร้อย")


def write_readme(
    vb_dir: Path,
    singer_name: str,
    has_variance: bool,
    has_vocoder: bool,
    copied_dicts: List[Tuple[str, Path]],
) -> None:
    """สร้างคู่มือติดตั้งสั้นๆ (ไทย/อังกฤษ) แนบไว้ใน Voicebank"""
    langs = ", ".join(code.upper() for code, _ in copied_dicts) or "TH, EN, JA"
    content = (
        f"# {singer_name} — OpenUtau DiffSinger Voicebank (3-Language)\n\n"
        f"- Supported Languages: {langs} (TH PRINTmov / EN ARPAbet / Clean JP)\n"
        f"- Acoustic Model: Included\n"
        f"- Variance Model: {'Included' if has_variance else 'Not included yet (Acoustic-only ready)'}\n"
        f"- NSF-HiFiGAN Vocoder: {'Included (dsvocoder/)' if has_vocoder else 'Use OpenUtau default / external NSF-HiFiGAN'}\n\n"
        "## วิธีติดตั้งใน OpenUtau (How to Install)\n"
        "1. เปิดโปรแกรม OpenUtau (หรือ Thai OpenUtau)\n"
        "2. ไปที่เมนู Tools -> Install Singers...\n"
        "3. เลือกไฟล์ .zip นี้แล้วกดติดตั้ง (ไม่ต้องแตกไฟล์เอง)\n"
        "4. เลือกนักร้องและตั้ง Phonemizer เป็น DiffSinger (รองรับ ไทย/อังกฤษ/ญี่ปุ่น)\n"
    )
    (vb_dir / "README.txt").write_text(content, encoding="utf-8")


def write_manifest(
    vb_dir: Path,
    singer_name: str,
    acoustic_files: List[str],
    variance_files: List[str],
    vocoder_files: List[str],
    copied_dicts: List[Tuple[str, Path]],
) -> None:
    """บันทึกไฟล์ voicebank_manifest.json เพื่อตรวจสอบองค์ประกอบภายในได้ทันที"""
    manifest = {
        "singer_name": singer_name,
        "format": "OpenUtau DiffSinger Voicebank (3-Language)",
        "languages": [code for code, _ in copied_dicts],
        "acoustic_models": acoustic_files,
        "variance_models": variance_files,
        "vocoder_models": vocoder_files,
        "dictionaries": [p.name for _, p in copied_dicts],
    }
    (vb_dir / "voicebank_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def create_openutau_zip(vb_dir: Path, zip_path: Path, log: Logger) -> Tuple[Path, int, float]:
    """บีบอัดโฟลเดอร์ Voicebank ให้มีโฟลเดอร์ชื่อนักร้องเป็น Root ภายใน .zip ตามมาตรฐาน OpenUtau"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(vb_dir.rglob("*")):
            if item.is_file():
                arcname = (Path(vb_dir.name) / item.relative_to(vb_dir)).as_posix()
                zf.write(item, arcname=arcname)
                file_count += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    log.info("[ZIP]", f"แพ็กไฟล์ .zip เสร็จสมบูรณ์: {zip_path} ({file_count} ไฟล์, {size_mb:.2f} MB)")
    return zip_path, file_count, size_mb


def sanitize_folder_name(name: str) -> str:
    """ทำความสะอาดชื่อโฟลเดอร์ให้ปลอดภัยกับระบบไฟล์ Windows"""
    cleaned = "".join("_" if c in '<>:"/\\|?*' else c for c in name.strip())
    return cleaned or "DiffSinger_3Lang"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DELTA SYNTH — OpenUtau 3-Language DiffSinger Voicebank Packager (.zip)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="โฟลเดอร์รากของ DiffSinger (ถ้าไม่ระบุจะค้นหาให้อัตโนมัติ)",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default=None,
        help="โฟลเดอร์ที่เก็บไฟล์ .onnx จาก export_onnx.py (ค่าเริ่มต้น: <DiffSinger>/artifacts/onnx_export)",
    )
    parser.add_argument(
        "--vocoder-onnx",
        type=str,
        default=None,
        help="ระบุไฟล์ nsf_hifigan.onnx เพิ่มเติม (หากไม่ได้อยู่ใน --onnx-dir)",
    )
    parser.add_argument(
        "--dict-dir",
        type=str,
        default=None,
        help="โฟลเดอร์พจนานุกรม 3 ภาษาเพิ่มเติม (ถ้าต้องการกำหนดเอง)",
    )
    parser.add_argument(
        "--singer-name",
        type=str,
        default="Kochujang",
        help="ชื่อนักร้องที่จะแสดงใน OpenUtau (ค่าเริ่มต้น: Kochujang)",
    )
    parser.add_argument(
        "--author",
        type=str,
        default="DELTA SYNTH",
        help="ชื่อผู้สร้าง Voicebank ใน character.txt (ค่าเริ่มต้น: DELTA SYNTH)",
    )
    parser.add_argument(
        "--web",
        type=str,
        default="https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger",
        help="ลิงก์เว็บไซต์หรือโปรเจกต์ใน character.txt",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1.0 (TH/EN/JP)",
        help="เวอร์ชันของ Voicebank (ค่าเริ่มต้น: 1.0 (TH/EN/JP))",
    )
    parser.add_argument(
        "--phonemizer",
        type=str,
        default=DEFAULT_PHONEMIZER,
        help=f"ชื่อ default_phonemizer ใน character.yaml (ค่าเริ่มต้น: {DEFAULT_PHONEMIZER})",
    )
    parser.add_argument(
        "--icon",
        type=str,
        default=None,
        help="ไฟล์รูปโปรไฟล์นักร้อง (.png / .bmp / .jpg) สำหรับ character.txt",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="ไฟล์เสียงตัวอย่างนักร้อง (.wav) สำหรับ character.txt",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="โฟลเดอร์ปลายทางสำหรับเก็บโฟลเดอร์ Voicebank และไฟล์ .zip",
    )
    parser.add_argument(
        "--keep-folder",
        action="store_true",
        help="เก็บโฟลเดอร์ Voicebank ที่ประกอบแล้วไว้คู่กับไฟล์ .zip (ค่าเริ่มต้นเก็บไว้เสมอ)",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="สร้างเฉพาะโฟลเดอร์ Voicebank โดยยังไม่บีบอัดเป็นไฟล์ .zip",
    )
    return parser


def main() -> int:
    configure_console_utf8()
    parser = build_arg_parser()
    args = parser.parse_args()
    log = Logger()

    print("=" * 74, flush=True)
    print("  DELTA SYNTH — OpenUtau 3-Language Voicebank Packager (TH / EN / JA)", flush=True)
    print("=" * 74, flush=True)

    root_dir = find_diffsinger_root(args.root)
    if root_dir is not None:
        log.info("[ROOT]", f"DiffSinger Root : {root_dir}")

    try:
        onnx_dir = find_onnx_dir(args.onnx_dir, root_dir)
    except FileNotFoundError as exc:
        log.info("[ERROR]", str(exc))
        return 1

    log.info("[ONNX]", f"ONNX Source Dir : {onnx_dir}")

    buckets = classify_onnx_files(onnx_dir)
    if not buckets["acoustic"]:
        log.info("[ERROR]", f"ไม่พบไฟล์ Acoustic .onnx ใน {onnx_dir} (จำเป็นต้องมีอย่างน้อย 1 โมเดล Acoustic)")
        return 1

    # เตรียมโฟลเดอร์ประกอบ Voicebank
    safe_name = sanitize_folder_name(args.singer_name)
    out_base = (
        Path(args.out).expanduser().resolve()
        if args.out
        else ((root_dir / "artifacts" / "openutau_voicebanks") if root_dir else (onnx_dir.parent / "openutau_voicebanks"))
    )
    vb_dir = out_base / safe_name
    if vb_dir.exists():
        shutil.rmtree(vb_dir)
    vb_dir.mkdir(parents=True, exist_ok=True)
    log.info("[STAGE]", f"กำลังประกอบ Voicebank ที่: {vb_dir}")

    # 1. คัดลอกไฟล์ Acoustic ONNX และไฟล์เสริม (.emb, phonemes.txt, speakers.json ฯลฯ)
    copied_acoustic: List[str] = []
    for fpath in buckets["acoustic"]:
        if fpath.stat().st_size == 0:
            log.info("[ERROR]", f"พบไฟล์ Acoustic ขนาด 0 bytes: {fpath}")
            return 1
        dst = vb_dir / fpath.name
        shutil.copy2(fpath, dst)
        copied_acoustic.append(dst.name)
        log.info("[ACOUSTIC]", f"เพิ่มโมเดล: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")

    for extra_ext in ("*.emb", "phonemes.txt", "phonemes.json", "*.phonemes.json", "speakers.json", "languages.json", "*.languages.json", "dsdict.yaml"):
        for extra_file in onnx_dir.rglob(extra_ext):
            if extra_file.is_file():
                dst = vb_dir / extra_file.name
                if not dst.exists():
                    shutil.copy2(extra_file, dst)
                    log.info("[EXTRA]", f"คัดลอกไฟล์เสริม: {dst.name}")

    # 2. คัดลอกไฟล์ Variance ONNX (ถ้ามี)
    copied_variance: List[str] = []
    if buckets["variance"]:
        var_sub = vb_dir / "dsvariance"
        var_sub.mkdir(parents=True, exist_ok=True)
        for fpath in buckets["variance"]:
            if fpath.stat().st_size == 0:
                log.info("[WARN]", f"ข้ามไฟล์ Variance ขนาด 0 bytes: {fpath.name}")
                continue
            dst = var_sub / fpath.name
            shutil.copy2(fpath, dst)
            copied_variance.append(f"dsvariance/{dst.name}")
            log.info("[VARIANCE]", f"เพิ่มโมเดล: dsvariance/{dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
    else:
        log.info("[INFO]", "ยังไม่พบโมเดล Variance .onnx — ประกอบเป็น Acoustic-only Voicebank พร้อมใช้งานทันที")

    # 3. คัดลอกไฟล์ NSF-HiFiGAN Vocoder (ถ้ามีใน --vocoder-onnx หรือ --onnx-dir)
    copied_vocoder: List[str] = []
    vocoder_sources: List[Path] = list(buckets["vocoder"])
    if args.vocoder_onnx:
        vp = Path(args.vocoder_onnx).expanduser().resolve()
        if vp.is_file():
            vocoder_sources.insert(0, vp)
        else:
            log.info("[WARN]", f"ไม่พบไฟล์ --vocoder-onnx ที่ระบุ: {vp}")

    vocoder_rel_path: Optional[str] = None
    if vocoder_sources:
        voc_src = vocoder_sources[0]
        voc_dir = vb_dir / "dsvocoder"
        voc_dir.mkdir(parents=True, exist_ok=True)
        voc_dst = voc_dir / voc_src.name
        shutil.copy2(voc_src, voc_dst)
        vocoder_rel_path = f"dsvocoder/{voc_dst.name}"
        copied_vocoder.append(vocoder_rel_path)
        (voc_dir / "vocoder.yaml").write_text(
            f"name: {voc_src.stem}\n"
            "type: nsf-hifigan\n"
            f"model: {voc_dst.name}\n"
            "sample_rate: 44100\n"
            "hop_size: 512\n"
            "num_mel_bins: 128\n",
            encoding="utf-8",
        )
        log.info("[VOCODER]", f"เพิ่ม Vocoder: {vocoder_rel_path} ({voc_dst.stat().st_size / (1024 * 1024):.2f} MB)")
    else:
        log.info("[INFO]", "ไม่พบไฟล์ nsf_hifigan.onnx — OpenUtau จะใช้ Vocoder มาตรฐานหรือไฟล์ที่คุณติดตั้งไว้")

    # 4. พจนานุกรม 3 ภาษา + langloader.yaml + dsconfig.yaml + character.txt/yaml + README
    copied_dicts, merged_dict = collect_trilingual_dictionaries(onnx_dir, root_dir, args.dict_dir, vb_dir, log)
    if copied_dicts:
        write_langloader_yaml(vb_dir, copied_dicts)

    prepare_dsconfig(
        onnx_dir=onnx_dir,
        vb_dir=vb_dir,
        acoustic_onnx_name=copied_acoustic[0],
        vocoder_rel_path=vocoder_rel_path,
        has_merged_dict=merged_dict is not None,
        log=log,
    )
    write_character_files(
        vb_dir=vb_dir,
        singer_name=args.singer_name,
        author=args.author,
        web=args.web,
        version=args.version,
        phonemizer=args.phonemizer,
        icon_src=args.icon,
        sample_src=args.sample,
        log=log,
    )
    write_readme(vb_dir, args.singer_name, bool(copied_variance), bool(copied_vocoder), copied_dicts)
    write_manifest(vb_dir, args.singer_name, copied_acoustic, copied_variance, copied_vocoder, copied_dicts)

    # 5. บีบอัดเป็นไฟล์ .zip สำหรับติดตั้งใน OpenUtau
    zip_path = out_base / f"{safe_name}_OpenUtau_3Lang.zip"
    if not args.no_zip:
        create_openutau_zip(vb_dir, zip_path, log)

    print("=" * 74, flush=True)
    log.info("[DONE]", f"ประกอบ OpenUtau Voicebank '{args.singer_name}' เสร็จสมบูรณ์!")
    print(f"  - โฟลเดอร์ Voicebank : {vb_dir}", flush=True)
    if not args.no_zip:
        print(f"  - ไฟล์ติดตั้ง .zip   : {zip_path}", flush=True)
        print("  - วิธีติดตั้ง        : เปิด OpenUtau -> Tools -> Install Singers... -> เลือกไฟล์ .zip นี้", flush=True)
    print("=" * 74, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())