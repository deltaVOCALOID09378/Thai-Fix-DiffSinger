#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DELTA SYNTH — DiffSinger ONNX Exporter v2.0 (Windows 11 PC & Google Colab)
ส่งออกโมเดล DiffSinger (Acoustic / Variance / NSF-HiFiGAN Vocoder) เป็นไฟล์ .onnx
รองรับระบบ 3 ภาษา (ไทย PRINTmov, อังกฤษ ARPAbet, ญี่ปุ่นแบบไม่มี prefix ja/)

ตัวอย่างการใช้งาน:
  1) อัตโนมัติ (ตรวจหา Checkpoint Acoustic/Variance ที่เทรนเสร็จแล้วทั้งหมด):
     python export_onnx.py

  2) บน Google Colab (ติดตั้งแพ็กเกจ ONNX ที่ขาดให้อัตโนมัติ + ส่งออก):
     python export_onnx.py --auto-install

  3) ส่งออกเฉพาะ Acoustic แบบระบุโฟลเดอร์และบังคับใช้ CPU (เหมาะกับ Windows PC):
     python export_onnx.py --mode acoustic --acoustic-exp thai_singer/Kochujang/Acoustic --cpu

  4) ส่งออกและแพ็กเป็นไฟล์ .zip พร้อมนำไปประกอบ OpenUtau Voicebank:
     python export_onnx.py --zip
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass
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


IGNORED_CKPT_ROOTS = {
    "pretrain",
    "pretrained",
    "vr",
    "rmvpe",
    "hubert",
    "nsf_hifigan",
    "hifigan",
    "vocoder",
    "hnsep",
}

DEFAULT_DICTIONARIES = [
    "thai_dict.txt",
    "arpasing_dict.txt",
    "japanese_dict.txt",
]

REQUIRED_ONNX_PACKAGES = [
    ("onnx", "onnx"),
    ("onnxscript", "onnxscript"),
    ("onnxruntime", "onnxruntime"),
]

REQUIRED_CORE_PACKAGES = [
    ("torch", "torch"),
    ("yaml", "pyyaml"),
]


@dataclass
class DiscoveredExp:
    kind: str  # "acoustic" | "variance" | "unknown"
    rel_exp: str
    exp_dir: Path
    latest_ckpt: Path
    latest_step: int
    total_ckpts: int


class Logger:
    def __init__(self) -> None:
        self.t0 = time.time()

    def info(self, tag: str, msg: str) -> None:
        elapsed = time.time() - self.t0
        print(f"[{elapsed:7.1f}s] {tag:<11} {msg}", flush=True)


def parse_step_from_name(filename: str) -> Optional[int]:
    """ดึงเลข step จากชื่อไฟล์ checkpoint เช่น model_ckpt_steps_100000.ckpt"""
    patterns = [
        r"steps?[_-]?(\d+)\.ckpt$",
        r"_(\d+)\.ckpt$",
    ]
    for pat in patterns:
        m = re.search(pat, filename, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def find_diffsinger_root(explicit_root: Optional[str]) -> Path:
    """ค้นหาโฟลเดอร์รากของ DiffSinger (รองรับทั้ง Windows PC และ Google Colab)"""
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
        if (cand / "scripts" / "export.py").is_file():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "ไม่พบโฟลเดอร์ DiffSinger ที่มีไฟล์ scripts/export.py\n"
        f"ตำแหน่งที่ตรวจสอบแล้ว:\n  - {searched}\n"
        "กรุณาระบุตำแหน่งด้วย --root เช่น: python export_onnx.py --root E:\\Thai_RVC_WebUI_v.1.1\\DiffSinger"
    )


def has_module(mod_name: str) -> bool:
    return importlib.util.find_spec(mod_name) is not None


def check_and_prepare_dependencies(auto_install: bool, log: Logger) -> None:
    """ตรวจสอบแพ็กเกจที่จำเป็นก่อน Export (ไม่ต้องพึ่งพา click)"""
    missing_core = [pip_name for mod, pip_name in REQUIRED_CORE_PACKAGES if not has_module(mod)]
    missing_onnx = [pip_name for mod, pip_name in REQUIRED_ONNX_PACKAGES if not has_module(mod)]

    if missing_core:
        log.info("[ERROR]", f"ไม่พบแพ็กเกจพื้นฐานใน Python ปัจจุบัน: {', '.join(missing_core)}")
        log.info("[HINT]", "กรุณาเปิดใช้งาน Virtual Environment ของ DiffSinger ก่อนรันสคริปต์นี้")
        sys.exit(1)

    if missing_onnx:
        log.info("[WARN]", f"ยังไม่ได้ติดตั้งแพ็กเกจสำหรับ Export ONNX: {', '.join(missing_onnx)}")
        if auto_install:
            log.info("[INSTALL]", f"กำลังติดตั้งอัตโนมัติ: pip install {' '.join(missing_onnx)}")
            cmd = [sys.executable, "-m", "pip", "install", "-q", *missing_onnx]
            ret = subprocess.run(cmd, check=False)
            if ret.returncode != 0:
                log.info("[ERROR]", f"ติดตั้งแพ็กเกจไม่สำเร็จ (exit code {ret.returncode})")
                sys.exit(ret.returncode)
            log.info("[OK]", "ติดตั้งแพ็กเกจ ONNX เรียบร้อยแล้ว")
        else:
            log.info(
                "[HINT]",
                f"กรุณารันคำสั่งนี้ก่อน หรือเพิ่ม --auto-install:\n"
                f"          {sys.executable} -m pip install {' '.join(missing_onnx)}",
            )
            sys.exit(1)
    else:
        log.info("[OK]", "แพ็กเกจ ONNX พร้อมใช้งานครบ (onnx, onnxscript, onnxruntime)")

    if has_module("onnxsim"):
        log.info("[INFO]", "ตรวจพบ onnxsim (พร้อมบีบอัดกราฟ ONNX อัตโนมัติหาก exporter รองรับ)")


def classify_experiment_dir(exp_dir: Path, ckpt_files: List[Path]) -> str:
    """จำแนกว่าโฟลเดอร์ Checkpoint เป็น Acoustic หรือ Variance จาก config.yaml และชื่อโฟลเดอร์"""
    cfg_file = exp_dir / "config.yaml"
    if cfg_file.is_file():
        try:
            text = cfg_file.read_text(encoding="utf-8", errors="ignore").lower()
            if "variance" in text and ("variancetask" in text or "variancebinarizer" in text):
                return "variance"
            if "acoustic" in text and ("acoustictask" in text or "acousticbinarizer" in text):
                return "acoustic"
        except OSError:
            pass

    joined = (str(exp_dir) + " " + " ".join(p.name for p in ckpt_files)).lower()
    if "variance" in joined:
        return "variance"
    if "acoustic" in joined or "model_ckpt_steps_" in joined:
        return "acoustic"
    return "unknown"


def discover_experiments(root_dir: Path) -> List[DiscoveredExp]:
    """สแกนหาโฟลเดอร์ Checkpoint ของ Acoustic และ Variance ภายใต้ checkpoints/ แบบ Recursive"""
    ckpt_root = root_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []

    grouped: Dict[Path, List[Tuple[int, Path]]] = {}
    for ckpt in ckpt_root.rglob("*.ckpt"):
        try:
            rel_parts = ckpt.relative_to(ckpt_root).parts
        except ValueError:
            continue
        if not rel_parts or rel_parts[0].lower() in IGNORED_CKPT_ROOTS or rel_parts[0].startswith("_auto_export_"):
            continue

        step = parse_step_from_name(ckpt.name)
        if step is None:
            continue
        grouped.setdefault(ckpt.parent, []).append((step, ckpt))

    results: List[DiscoveredExp] = []
    for exp_dir, items in grouped.items():
        items.sort(key=lambda x: x[0])
        latest_step, latest_ckpt = items[-1]
        rel_exp = exp_dir.relative_to(ckpt_root).as_posix()
        kind = classify_experiment_dir(exp_dir, [p for _, p in items])
        results.append(
            DiscoveredExp(
                kind=kind,
                rel_exp=rel_exp,
                exp_dir=exp_dir,
                latest_ckpt=latest_ckpt,
                latest_step=latest_step,
                total_ckpts=len(items),
            )
        )

    order = {"acoustic": 0, "variance": 1, "unknown": 2}
    results.sort(key=lambda e: (order.get(e.kind, 9), -e.latest_step, e.rel_exp))
    return results


def resolve_manual_exp(root_dir: Path, exp_arg: str, expected_kind: str) -> DiscoveredExp:
    """ตรวจสอบโฟลเดอร์ --acoustic-exp หรือ --variance-exp ที่ผู้ใช้ระบุเอง"""
    ckpt_root = root_dir / "checkpoints"
    raw_path = Path(exp_arg)
    if raw_path.is_absolute() and raw_path.is_dir():
        exp_dir = raw_path
        try:
            rel_exp = exp_dir.relative_to(ckpt_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"โฟลเดอร์ {exp_dir} ต้องอยู่ภายใน {ckpt_root} เพื่อให้ scripts/export.py อ้างอิงได้"
            ) from exc
    else:
        rel_exp = exp_arg.replace("\\", "/").strip("/")
        exp_dir = ckpt_root / rel_exp

    if not exp_dir.is_dir():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ Checkpoint: {exp_dir}")

    ckpts: List[Tuple[int, Path]] = []
    for p in exp_dir.glob("*.ckpt"):
        step = parse_step_from_name(p.name)
        if step is not None:
            ckpts.append((step, p))

    if not ckpts:
        raise FileNotFoundError(f"ไม่พบไฟล์ *.ckpt ที่มีหมายเลข step ในโฟลเดอร์: {exp_dir}")

    ckpts.sort(key=lambda x: x[0])
    latest_step, latest_ckpt = ckpts[-1]
    return DiscoveredExp(
        kind=expected_kind,
        rel_exp=rel_exp,
        exp_dir=exp_dir,
        latest_ckpt=latest_ckpt,
        latest_step=latest_step,
        total_ckpts=len(ckpts),
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


def stage_exp_if_needed(
    root_dir: Path,
    exp_info: DiscoveredExp,
    kind: str,
    forced_ckpt: Optional[int],
    log: Logger,
) -> Tuple[str, Optional[Path]]:
    """
    หากโฟลเดอร์ Checkpoint ไม่มี config.yaml คู่กัน หรือชื่อไฟล์ไม่ใช่ model_ckpt_steps_<N>.ckpt
    ให้สร้างโฟลเดอร์ชั่วคราวแบบ zero-copy hardlink พร้อม config.yaml อัตโนมัติ
    """
    has_cfg = (exp_info.exp_dir / "config.yaml").is_file()
    is_std_name = bool(re.fullmatch(r"model_ckpt_steps_\d+\.ckpt", exp_info.latest_ckpt.name, re.IGNORECASE))
    if has_cfg and is_std_name:
        return exp_info.rel_exp, None

    step_num = forced_ckpt if forced_ckpt is not None else exp_info.latest_step
    temp_name = f"_auto_export_{kind}_{uuid.uuid4().hex[:6]}"
    temp_dir = root_dir / "checkpoints" / temp_name
    temp_dir.mkdir(parents=True, exist_ok=True)

    _link_or_copy(exp_info.latest_ckpt, temp_dir / f"model_ckpt_steps_{step_num}.ckpt")

    cfg_candidates = [
        exp_info.exp_dir / "config.yaml",
        exp_info.exp_dir.parent / "config.yaml",
        root_dir / "configs" / f"{kind}_thai_finetune.yaml",
        root_dir / "configs" / f"{kind}_config.yaml",
        root_dir / "configs" / f"{kind}_kochujang_pc.yaml",
        root_dir / "configs" / f"{kind}.yaml",
    ]
    for cand in cfg_candidates:
        if cand.is_file():
            shutil.copy2(str(cand), str(temp_dir / "config.yaml"))
            log.info("[STAGE]", f"เตรียม config.yaml อัตโนมัติจาก {cand.name} -> checkpoints/{temp_name}")
            break

    for extra_name in ("dictionary.txt", "dsdict.yaml", "phonemes.json"):
        for search_dir in (exp_info.exp_dir, exp_info.exp_dir.parent):
            extra_src = search_dir / extra_name
            if extra_src.is_file():
                shutil.copy2(str(extra_src), str(temp_dir / extra_name))
                break

    return temp_name, temp_dir


def run_streaming_command(cmd: List[str], cwd: Path, env: Dict[str, str], prefix: str, log: Logger) -> int:
    """รันคำสั่งย่อยพร้อมแสดง Log แบบเรียลไทม์ (ไม่กลืน stderr)"""
    log.info("[CMD]", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip("\r\n")
        if text:
            log.info(prefix, text)
    return proc.wait()


def verify_onnx_files(out_dir: Path, skip_verify: bool, log: Logger) -> List[Tuple[Path, float, str]]:
    """ตรวจสอบไฟล์ .onnx ที่ส่งออกแล้วว่ามีขนาดสมบูรณ์และโครงสร้างผ่านมาตรฐาน ONNX"""
    onnx_files = sorted(out_dir.rglob("*.onnx"))
    results: List[Tuple[Path, float, str]] = []

    if not onnx_files:
        log.info("[WARN]", f"ไม่พบไฟล์ .onnx ในโฟลเดอร์ปลายทาง: {out_dir}")
        return results

    onnx_mod = None
    if not skip_verify and has_module("onnx"):
        import onnx as onnx_mod  # type: ignore

    for fpath in onnx_files:
        size_mb = fpath.stat().st_size / (1024 * 1024)
        status = "OK"
        if fpath.stat().st_size == 0:
            status = "EMPTY (0 bytes)"
        elif onnx_mod is not None:
            try:
                onnx_mod.checker.check_model(str(fpath))
                status = "VALID ONNX"
            except Exception as exc:
                status = f"CHECK FAILED: {exc}"
        results.append((fpath, size_mb, status))
        log.info("[VERIFY]", f"{fpath.name} ({size_mb:.2f} MB) -> {status}")

    return results


def sync_trilingual_dictionaries(root_dir: Path, out_dir: Path, log: Logger) -> List[Path]:
    """คัดลอกพจนานุกรม 3 ภาษา (ไทย/อังกฤษ/ญี่ปุ่น) ไปยังโฟลเดอร์ Export เพื่อพร้อมใช้งานใน OpenUtau"""
    src_dict_dir = root_dir / "dictionaries"
    dst_dict_dir = out_dir / "dictionaries"
    copied: List[Path] = []

    if not src_dict_dir.is_dir():
        log.info("[WARN]", f"ไม่พบโฟลเดอร์ dictionaries/ ที่ {src_dict_dir}")
        return copied

    dst_dict_dir.mkdir(parents=True, exist_ok=True)
    for fname in DEFAULT_DICTIONARIES:
        src = src_dict_dir / fname
        if src.is_file():
            dst = dst_dict_dir / fname
            shutil.copy2(src, dst)
            copied.append(dst)

    if copied:
        names = ", ".join(p.name for p in copied)
        log.info("[DICT]", f"คัดลอกพจนานุกรม 3 ภาษาแล้ว ({len(copied)} ไฟล์): {names}")
    return copied


def build_zip_path(out_dir: Path) -> Path:
    """สร้างพาธไฟล์ .zip อย่างปลอดภัยแม้ชื่อโฟลเดอร์ปลายทางจะมีจุด (เช่น onnx_v1.0)"""
    return out_dir.parent / f"{out_dir.name}.zip"


def create_zip_bundle(out_dir: Path, zip_path: Path, log: Logger) -> Path:
    """บีบอัดโฟลเดอร์ ONNX ที่ส่งออกเสร็จแล้วเป็นไฟล์ .zip"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(out_dir.rglob("*")):
            if item.is_file() and item.resolve() != zip_path.resolve():
                zf.write(item, arcname=item.relative_to(out_dir))
                file_count += 1
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    log.info("[ZIP]", f"สร้างไฟล์แพ็กเกจเรียบร้อย: {zip_path} ({file_count} ไฟล์, {size_mb:.2f} MB)")
    return zip_path


def validate_cli_args(args: argparse.Namespace) -> Optional[str]:
    """ตรวจสอบพารามิเตอร์ที่ขัดแย้งกันหรือเกินช่วงตั้งแต่เริ่มต้น"""
    if args.export_spk and args.freeze_spk:
        return "ไม่สามารถใช้ --export-spk และ --freeze-spk พร้อมกันได้ กรุณาเลือกอย่างใดอย่างหนึ่ง"
    if args.freeze_gender is not None and not (-1.0 <= args.freeze_gender <= 1.0):
        return f"ค่า --freeze-gender ต้องอยู่ระหว่าง -1.0 ถึง 1.0 (ได้รับ {args.freeze_gender})"
    if args.acoustic_ckpt is not None and args.acoustic_ckpt < 0:
        return "ค่า --acoustic-ckpt ต้องไม่ติดลบ"
    if args.variance_ckpt is not None and args.variance_ckpt < 0:
        return "ค่า --variance-ckpt ต้องไม่ติดลบ"
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DELTA SYNTH — DiffSinger ONNX Exporter v2.0 (Windows 11 PC & Google Colab)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--root", type=str, default=None, help="โฟลเดอร์รากของ DiffSinger (ค้นหาให้อัตโนมัติถ้าไม่ระบุ)")
    parser.add_argument(
        "--mode",
        choices=["auto", "acoustic", "variance", "both", "vocoder"],
        default="auto",
        help="โหมดส่งออก: auto | acoustic | variance | both | vocoder (ค่าเริ่มต้น: auto)",
    )
    parser.add_argument("--acoustic-exp", type=str, default=None, help="เส้นทางย่อยภายใต้ checkpoints/ ของ Acoustic")
    parser.add_argument("--acoustic-ckpt", type=int, default=None, help="หมายเลข step ของ Acoustic ที่ต้องการส่งออก")
    parser.add_argument("--variance-exp", type=str, default=None, help="เส้นทางย่อยภายใต้ checkpoints/ ของ Variance")
    parser.add_argument("--variance-ckpt", type=int, default=None, help="หมายเลข step ของ Variance ที่ต้องการส่งออก")
    parser.add_argument("--vocoder-config", type=str, default=None, help="ไฟล์ config สำหรับส่งออก NSF-HiFiGAN Vocoder")
    parser.add_argument("--vocoder-ckpt", type=str, default=None, help="ไฟล์ checkpoint ของ NSF-HiFiGAN Vocoder")
    parser.add_argument("--out", type=str, default=None, help="โฟลเดอร์ปลายทาง (ค่าเริ่มต้น: <DiffSinger>/artifacts/onnx_export)")
    parser.add_argument("--freeze-gender", type=float, default=None, help="(Acoustic) ค่าคงที่ gender ช่วง -1.0 ถึง 1.0")
    parser.add_argument("--freeze-velocity", action="store_true", help="(Acoustic) ล็อกค่าเริ่มต้นของ velocity ลงในโมเดล")
    parser.add_argument("--freeze-glide", action="store_true", help="(Variance) ล็อกค่าเริ่มต้นของ glide embedding ลงในโมเดล")
    parser.add_argument("--freeze-expr", action="store_true", help="(Variance) ล็อกค่าเริ่มต้นของ pitch expressiveness ลงในโมเดล")
    parser.add_argument("--export-spk", action="append", default=None, help="(Multi-speaker) ระบุ speaker ที่ต้องการส่งออก")
    parser.add_argument("--freeze-spk", type=str, default=None, help="(Multi-speaker) ล็อก speaker หนึ่งตัวลงในโมเดล")
    parser.add_argument("--cpu", action="store_true", help="บังคับใช้ CPU (FP32) ในการส่งออก")
    parser.add_argument("--auto-install", action="store_true", help="ติดตั้ง onnx / onnxscript / onnxruntime ให้อัตโนมัติ")
    parser.add_argument("--skip-verify", action="store_true", help="ข้ามการตรวจสอบกราฟด้วย onnx.checker")
    parser.add_argument("--zip", action="store_true", help="บีบอัดผลลัพธ์เป็นไฟล์ .zip")
    parser.add_argument("--list", action="store_true", help="แสดงรายชื่อ Checkpoint ที่ตรวจพบแล้วจบการทำงาน")
    return parser


def main() -> int:
    configure_console_utf8()
    parser = build_arg_parser()
    args = parser.parse_args()
    log = Logger()

    err_msg = validate_cli_args(args)
    if err_msg:
        log.info("[ERROR]", err_msg)
        return 1

    print("=" * 74, flush=True)
    print("  DELTA SYNTH — DiffSinger ONNX Exporter v2.0 (3-Language TH / EN / JA)", flush=True)
    print("=" * 74, flush=True)

    try:
        root_dir = find_diffsinger_root(args.root)
    except FileNotFoundError as exc:
        log.info("[ERROR]", str(exc))
        return 1

    log.info("[ROOT]", f"DiffSinger Root : {root_dir}")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (root_dir / "artifacts" / "onnx_export")
    log.info("[OUT]", f"Output Directory: {out_dir}")

    discovered = discover_experiments(root_dir)
    if args.list:
        if not discovered:
            log.info("[INFO]", f"ไม่พบไฟล์ *.ckpt ภายใต้ {root_dir / 'checkpoints'}")
        else:
            log.info("[LIST]", f"พบโฟลเดอร์ Checkpoint ทั้งหมด {len(discovered)} รายการ:")
            for idx, item in enumerate(discovered, start=1):
                size_mb = item.latest_ckpt.stat().st_size / (1024 * 1024)
                log.info(
                    f"  #{idx}",
                    f"[{item.kind.upper():8s}] {item.rel_exp} -> {item.latest_ckpt.name} "
                    f"(step {item.latest_step:,}, {size_mb:.1f} MB, ทั้งหมด {item.total_ckpts} ไฟล์)",
                )
        return 0

    check_and_prepare_dependencies(args.auto_install, log)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root_dir}{os.pathsep}{existing_pp}" if existing_pp else str(root_dir)
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        log.info("[DEVICE]", "บังคับโหมด CPU (FP32) ตามพารามิเตอร์ --cpu")
    else:
        import torch  # type: ignore

        if torch.cuda.is_available():
            log.info("[DEVICE]", f"ตรวจพบ GPU: {torch.cuda.get_device_name(0)}")
        else:
            log.info("[DEVICE]", "ไม่พบ CUDA GPU — กำลังใช้งานโหมด CPU (FP32)")

    out_dir.mkdir(parents=True, exist_ok=True)
    export_script = root_dir / "scripts" / "export.py"

    if args.mode == "vocoder":
        if not args.vocoder_config:
            log.info("[ERROR]", "โหมด vocoder จำเป็นต้องระบุ --vocoder-config <path/to/config.yaml>")
            return 1
        cmd = [
            sys.executable,
            "-u",
            str(export_script),
            "nsf_hifigan",
            "--config",
            str(Path(args.vocoder_config).expanduser().resolve()),
            "--out",
            str(out_dir),
        ]
        if args.vocoder_ckpt:
            cmd.extend(["--ckpt", str(Path(args.vocoder_ckpt).expanduser().resolve())])

        rc = run_streaming_command(cmd, cwd=root_dir, env=env, prefix="[VOCODER]", log=log)
        if rc != 0:
            log.info("[ERROR]", f"ส่งออก NSF-HiFiGAN ล้มเหลว (exit code {rc})")
            return rc
        verify_onnx_files(out_dir, args.skip_verify, log)
        if args.zip:
            create_zip_bundle(out_dir, build_zip_path(out_dir), log)
        return 0

    try:
        acoustic_target = (
            resolve_manual_exp(root_dir, args.acoustic_exp, "acoustic")
            if args.acoustic_exp
            else next((e for e in discovered if e.kind == "acoustic"), None)
        )
        variance_target = (
            resolve_manual_exp(root_dir, args.variance_exp, "variance")
            if args.variance_exp
            else next((e for e in discovered if e.kind == "variance"), None)
        )
    except (FileNotFoundError, ValueError) as exc:
        log.info("[ERROR]", str(exc))
        return 1

    tasks: List[Tuple[str, DiscoveredExp, Optional[int]]] = []
    if args.mode in ("auto", "acoustic", "both"):
        if acoustic_target is not None:
            tasks.append(("acoustic", acoustic_target, args.acoustic_ckpt))
        elif args.mode in ("acoustic", "both"):
            log.info("[ERROR]", "ไม่พบ Checkpoint ของ Acoustic — กรุณาระบุผ่าน --acoustic-exp")
            return 1
        else:
            log.info("[SKIP]", "ไม่พบ Checkpoint ของ Acoustic ใน checkpoints/")

    if args.mode in ("auto", "variance", "both"):
        if variance_target is not None:
            tasks.append(("variance", variance_target, args.variance_ckpt))
        elif args.mode in ("variance", "both"):
            log.info("[ERROR]", "ไม่พบ Checkpoint ของ Variance — กรุณาระบุผ่าน --variance-exp")
            return 1
        else:
            log.info("[SKIP]", "ยังไม่มี Checkpoint ของ Variance — จะส่งออกเฉพาะ Acoustic ให้ก่อน")

    if not tasks:
        log.info("[ERROR]", "ไม่พบโมเดลที่พร้อมส่งออกเลย (ลองรัน python export_onnx.py --list เพื่อตรวจสอบ)")
        return 1

    for kind, exp_info, forced_ckpt in tasks:
        display_step = forced_ckpt if forced_ckpt is not None else exp_info.latest_step
        sub_out = out_dir if len(tasks) == 1 else (out_dir / kind)
        sub_out.mkdir(parents=True, exist_ok=True)

        temp_dir: Optional[Path] = None
        try:
            exp_name_arg, temp_dir = stage_exp_if_needed(root_dir, exp_info, kind, forced_ckpt, log)
            log.info(
                "[EXPORT]",
                f"กำลังส่งออก {kind.upper()} | exp='{exp_info.rel_exp}' | step={display_step:,} -> {sub_out}",
            )
            cmd = [
                sys.executable,
                "-u",
                str(export_script),
                kind,
                "--exp",
                exp_name_arg,
                "--out",
                str(sub_out),
            ]
            if forced_ckpt is not None:
                cmd.extend(["--ckpt", str(forced_ckpt)])

            if kind == "acoustic":
                if args.freeze_gender is not None:
                    cmd.extend(["--freeze_gender", str(args.freeze_gender)])
                if args.freeze_velocity:
                    cmd.append("--freeze_velocity")
            elif kind == "variance":
                if args.freeze_glide:
                    cmd.append("--freeze_glide")
                if args.freeze_expr:
                    cmd.append("--freeze_expr")

            if args.export_spk:
                for spk in args.export_spk:
                    cmd.extend(["--export_spk", spk])
            if args.freeze_spk:
                cmd.extend(["--freeze_spk", args.freeze_spk])

            rc = run_streaming_command(cmd, cwd=root_dir, env=env, prefix=f"[{kind.upper()}]", log=log)
            if rc != 0:
                log.info("[ERROR]", f"ส่งออก {kind.upper()} ล้มเหลว (exit code {rc})")
                return rc
            log.info("[DONE]", f"ส่งออก {kind.upper()} เสร็จสมบูรณ์!")
        finally:
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    verified = verify_onnx_files(out_dir, args.skip_verify, log)
    sync_trilingual_dictionaries(root_dir, out_dir, log)

    if args.zip:
        create_zip_bundle(out_dir, build_zip_path(out_dir), log)

    print("=" * 74, flush=True)
    log.info("[SUMMARY]", f"ส่งออกเสร็จสมบูรณ์ทั้งหมด {len(verified)} ไฟล์ .onnx ที่ {out_dir}")
    for fpath, size_mb, status in verified:
        rel_p = fpath.relative_to(out_dir)
        print(f"  - {rel_p}  ({size_mb:.2f} MB)  [{status}]", flush=True)
    print("=" * 74, flush=True)

    failed = [r for r in verified if "FAILED" in r[2] or "EMPTY" in r[2]]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
