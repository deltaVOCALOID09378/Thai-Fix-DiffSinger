#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==============================================================================
# File Name   : export_ckpt_to_onnx_menu.py
# Version     : 1.5.0 (UTF-8 Safe, Full-Key Model Detect, Extended Config Fallback, --cpu)
# Location    : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\export_ckpt_to_onnx_menu.py
# Function    : Local CKPT to ONNX Exporter for Thai-Fix-DiffSinger (CLI & Menu)
# Credits     : Made And Checked By DELTA SYNTH & All Agentic AI
#               Original by DELTA SYNTH & Thai-Fix-DiffSinger
# ==============================================================================

import argparse
import os
import re
import shutil
import subprocess
import sys
import traceback
import uuid
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _configure_console_utf8() -> None:
    """ป้องกัน UnicodeEncodeError บน Windows Command Prompt / PowerShell (cp874)"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_configure_console_utf8()

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from ds_notifier import DiffSingerNotificationHub
except Exception:
    class DiffSingerNotificationHub:
        @classmethod
        def alert(cls, msg_th, msg_en="", level="info", component="ONNXExporter", **kwargs):
            print(f"[{level.upper()}] [{component}] {msg_th}", flush=True)
            return msg_th


_SKIP_SCAN_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".ipynb_checkpoints",
    "logs",
    "lightning_logs",
    "pretrain",
    "pretrained",
    "rmvpe",
    "vr",
    "hubert",
}


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def scan_ckpt_files(base_dir: Path) -> List[Path]:
    """ค้นหาไฟล์ .ckpt ทั้งหมดภายในโฟลเดอร์งาน (ข้ามโฟลเดอร์ระบบ/ชั่วคราวเพื่อความเร็ว)"""
    ckpt_list: List[Path] = []
    if not base_dir.exists() or not base_dir.is_dir():
        return ckpt_list

    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [
            d for d in dirs
            if d.lower() not in _SKIP_SCAN_DIRS and not d.startswith((".", "_auto_export_"))
        ]
        for file_name in files:
            if file_name.lower().endswith(".ckpt"):
                ckpt_list.append(Path(root) / file_name)
    ckpt_list.sort(key=_safe_mtime, reverse=True)
    return ckpt_list


def _extract_step_number(ckpt_path: Path) -> str:
    """ดึงเลข Step จากชื่อไฟล์ เช่น model_ckpt_steps_84000.ckpt -> 84000"""
    match = re.search(r"steps[_-]?(\d+)", ckpt_path.stem, re.IGNORECASE)
    if match:
        return match.group(1)
    digits = re.findall(r"(\d+)", ckpt_path.stem)
    return digits[-1] if digits else "0"


def _detect_model_mode_fast(ckpt_path: Path) -> Optional[str]:
    """ตรวจสอบประเภทโมเดลจากชื่อไฟล์ โฟลเดอร์แม่ และ config.yaml โดยไม่ต้องโหลดไฟล์ใหญ่"""
    hint_text = f"{ckpt_path.parent.name} {ckpt_path.name}".lower()
    if any(tok in hint_text for tok in ("variance", "var_", "_var", "pitch", "duration")):
        return "variance"
    if any(tok in hint_text for tok in ("acoustic", "aco_", "_aco")):
        return "acoustic"

    cfg_sibling = ckpt_path.parent / "config.yaml"
    if cfg_sibling.is_file():
        cfg_txt = cfg_sibling.read_text(encoding="utf-8", errors="ignore").lower()
        if any(tok in cfg_txt for tok in ("variancetask", "variance_binarizer", "predict_pitch", "predict_dur")):
            return "variance"
        if any(tok in cfg_txt for tok in ("acoustictask", "acoustic_binarizer", "shallow_diffusion")):
            return "acoustic"
    return None


def _detect_model_mode_deep(ckpt_path: Path) -> Tuple[str, int]:
    """Fallback: ตรวจสอบคีย์ทั้งหมดใน state_dict (ไม่ตัดแค่ 100 คีย์แรก) เพื่อแยกประเภทโมเดลแม่นยำ"""
    import torch

    try:
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(ckpt_path), map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise ValueError("โครงสร้างไฟล์ .ckpt ไม่ถูกต้อง (ไม่พบ Dictionary ของ State Dict)")

    state_dict = checkpoint.get("state_dict", checkpoint)
    keys = list(state_dict.keys())
    variance_tokens = (
        "dur_predictor",
        "pitch_predictor",
        "energy_predictor",
        "breathiness_predictor",
        "tension_predictor",
        "voicing_predictor",
        "variance_predictor",
    )
    if any(any(tok in k.lower() for tok in variance_tokens) for k in keys):
        return "variance", len(keys)
    return "acoustic", len(keys)


def _link_or_copy(src: Path, dst: Path) -> None:
    """ใช้ Hardlink บนดิสก์เดียวกัน (0 ms, 0 bytes) แล้วค่อย fallback เป็น copy2 เมื่อข้ามไดรฟ์"""
    if dst.exists():
        return
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


def _prepare_exp_workspace(ckpt_path: Path, mode: str, step_str: str) -> Tuple[str, Optional[Path]]:
    """
    เตรียมโครงสร้าง checkpoints/<exp_name>/model_ckpt_steps_<step>.ckpt และ config.yaml
    ให้ตรงตามมาตรฐานที่ scripts/export.py ต้องการ
    """
    checkpoints_root = SCRIPT_DIR / "checkpoints"
    checkpoints_root.mkdir(parents=True, exist_ok=True)

    is_standard_ckpt_name = bool(re.fullmatch(r"model_ckpt_steps_\d+\.ckpt", ckpt_path.name, re.IGNORECASE))

    if (
        is_standard_ckpt_name
        and ckpt_path.parent.parent.resolve() == checkpoints_root.resolve()
        and (ckpt_path.parent / "config.yaml").is_file()
    ):
        return ckpt_path.parent.name, None

    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", ckpt_path.stem)[:40]
    exp_name = f"_auto_export_{safe_stem}_{uuid.uuid4().hex[:6]}"
    exp_dir = checkpoints_root / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    target_ckpt_name = f"model_ckpt_steps_{step_str}.ckpt" if step_str != "0" else "model_ckpt_steps_0.ckpt"
    _link_or_copy(ckpt_path, exp_dir / target_ckpt_name)

    # ค้นหา config.yaml ครบทุกรูปแบบชื่อที่ใช้ในโปรเจกต์ Thai-Fix-DiffSinger
    config_candidates = [
        ckpt_path.parent / "config.yaml",
        ckpt_path.parent.parent / "config.yaml",
        SCRIPT_DIR / "configs" / f"{mode}_thai_finetune.yaml",
        SCRIPT_DIR / "configs" / f"{mode}_config.yaml",
        SCRIPT_DIR / "configs" / f"{mode}_kochujang_pc.yaml",
        SCRIPT_DIR / "configs" / f"{mode}.yaml",
    ]
    staged_cfg = exp_dir / "config.yaml"
    for cand in config_candidates:
        if cand.is_file():
            shutil.copy2(str(cand), str(staged_cfg))
            print(f"[INFO] ใช้ไฟล์ Config: {cand.name}", flush=True)
            break

    for extra_name in ("dictionary.txt", "dsdict.yaml", "phonemes.json"):
        for search_dir in (ckpt_path.parent, ckpt_path.parent.parent):
            extra_src = search_dir / extra_name
            if extra_src.is_file():
                shutil.copy2(str(extra_src), str(exp_dir / extra_name))
                break

    return exp_name, exp_dir


def _resolve_target_ckpts(target_path: Path, export_all_in_dir: bool = False) -> List[Path]:
    """แปลงพาร์ธเป้าหมาย (ไฟล์หรือโฟลเดอร์) ให้เป็นรายการไฟล์ .ckpt ที่พร้อมใช้งาน"""
    if target_path.is_file():
        if target_path.suffix.lower() != ".ckpt":
            msg = f"นามสกุลไฟล์ไม่ถูกต้อง (ต้องเป็น .ckpt เท่านั้น): {target_path.name}"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
            return []
        return [target_path]

    if target_path.is_dir():
        found_ckpts = scan_ckpt_files(target_path)
        if not found_ckpts:
            msg = f"ไม่พบไฟล์ .ckpt ภายในโฟลเดอร์เป้าหมาย: {target_path}"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
            return []

        if export_all_in_dir:
            print(f"[AUTO-MODE] พบไฟล์ .ckpt ในโฟลเดอร์จำนวน {len(found_ckpts)} ไฟล์ (กำลังส่งออกทั้งหมด)", flush=True)
            return found_ckpts

        latest_ckpt = found_ckpts[0]
        print(f"[AUTO-MODE] ตรวจพบพาร์ธระดับโฟลเดอร์ -> เลือกไฟล์ .ckpt ล่าสุดอัตโนมัติ: {latest_ckpt.name}", flush=True)
        return [latest_ckpt]

    msg = f"ไม่พบไฟล์หรือโฟลเดอร์ต้นฉบับ: {target_path}"
    print(f"[ERROR] {msg}", flush=True)
    DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
    return []


def export_ckpt_to_onnx(ckpt_path: Path, forced_mode: Optional[str] = None, force_cpu: bool = False) -> bool:
    """ฟังก์ชันหลักสำหรับแปลงไฟล์ .ckpt เป็น .onnx (ไม่เขียนทับไฟล์ต้นฉบับ)"""
    if not ckpt_path.exists() or not ckpt_path.is_file():
        msg = f"ไม่พบไฟล์ต้นฉบับ: {ckpt_path}"
        print(f"[ERROR] {msg}", flush=True)
        DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
        return False

    step_str = _extract_step_number(ckpt_path)
    out_dir = ckpt_path.parent / f"{ckpt_path.stem}_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n--------------------------------------------------------------------------", flush=True)
    print("[INFO] กำลังเริ่มกระบวนการส่งออกโมเดล (Export CKPT -> ONNX)", flush=True)
    print(f"  - ไฟล์ต้นฉบับ (CKPT) : {ckpt_path}", flush=True)
    print(f"  - หมายเลข Step       : {step_str}", flush=True)
    print(f"  - โฟลเดอร์ปลายทาง    : {out_dir}", flush=True)
    print("--------------------------------------------------------------------------", flush=True)

    temp_exp_dir: Optional[Path] = None
    try:
        try:
            import onnx
        except ImportError:
            msg = f"ไม่พบไลบรารี onnx กรุณาติดตั้งด้วย: {sys.executable} -m pip install onnx onnxscript onnxruntime"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
            return False

        diffsinger_exporter = SCRIPT_DIR / "scripts" / "export.py"
        if not diffsinger_exporter.is_file():
            msg = f"ไม่พบสคริปต์ส่งออกหลักที่: {diffsinger_exporter}"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
            return False

        mode = forced_mode or _detect_model_mode_fast(ckpt_path)
        if mode is not None:
            print(f"[INFO] ตรวจพบประเภทโมเดลแบบเร็ว (Metadata): {mode.upper()}", flush=True)
        else:
            print("[INFO] กำลังตรวจสอบโครงสร้าง State Dict เพื่อแยกประเภทโมเดล...", flush=True)
            mode, n_keys = _detect_model_mode_deep(ckpt_path)
            print(f"[INFO] ตรวจพบประเภทโมเดล: {mode.upper()} (จำนวนเลเยอร์: {n_keys} คีย์)", flush=True)

        exp_name, temp_exp_dir = _prepare_exp_workspace(ckpt_path, mode, step_str)
        if not (SCRIPT_DIR / "checkpoints" / exp_name / "config.yaml").is_file():
            msg = f"ไม่พบไฟล์ config.yaml สำหรับโมเดล {mode} กรุณาวาง config.yaml คู่กับไฟล์ .ckpt"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="error", component="ONNXExporter")
            return False

        cmd = [
            sys.executable,
            "-u",
            str(diffsinger_exporter),
            mode,
            "--exp",
            exp_name,
            "--out",
            str(out_dir),
        ]
        if step_str != "0":
            cmd.extend(["--ckpt", step_str])

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = f"{SCRIPT_DIR}{os.pathsep}{env.get('PYTHONPATH', '')}"
        env["ORT_DIRECTML_DEVICE_ID"] = "0"
        if force_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
            print("[INFO] บังคับใช้โหมด CPU (FP32) ตามพารามิเตอร์ --cpu", flush=True)

        DiffSingerNotificationHub.alert(
            f"กำลังส่งออก {mode.upper()} (Step {step_str}) -> {out_dir.name}",
            level="info",
            component="ONNXExporter",
        )
        print(f"[INFO] เรียกใช้ตัวส่งออก DiffSinger: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env, check=False)
        if result.returncode != 0:
            msg = f"ส่งออก ONNX ไม่สำเร็จ (Exit Code: {result.returncode})"
            print(f"[ERROR] {msg}", flush=True)
            DiffSingerNotificationHub.alert(
                msg,
                level="error",
                component="ONNXExporter",
                desktop_toast=True,
                play_sound=True,
            )
            return False

        exported_onnx_files = sorted(out_dir.rglob("*.onnx"))
        if not exported_onnx_files:
            msg = f"คำสั่งจบการทำงานปกติ แต่ไม่พบไฟล์ .onnx ในโฟลเดอร์: {out_dir}"
            print(f"[WARNING] {msg}", flush=True)
            DiffSingerNotificationHub.alert(msg, level="warning", component="ONNXExporter")
            return False

        for onnx_file in exported_onnx_files:
            onnx.checker.check_model(str(onnx_file))
            size_mb = onnx_file.stat().st_size / (1024 * 1024)
            print(f"[SUCCESS] ส่งออกและตรวจสอบความถูกต้องสำเร็จ: {onnx_file.name} ({size_mb:.1f} MB)", flush=True)

        DiffSingerNotificationHub.alert(
            f"ส่งออกไฟล์ ONNX สำเร็จ ({len(exported_onnx_files)} ไฟล์) ที่ {out_dir.name}",
            "ONNX export completed and verified",
            level="success",
            component="ONNXExporter",
            desktop_toast=True,
            play_sound=True,
        )
        return True

    except KeyboardInterrupt:
        print("\n[WARNING] ยกเลิกการส่งออกโดยผู้ใช้", flush=True)
        return False
    except Exception as exc:
        print(f"[ERROR] เกิดข้อผิดพลาดระหว่างการส่งออกโมเดล: {exc}", flush=True)
        traceback.print_exc()
        DiffSingerNotificationHub.alert(f"เกิดข้อผิดพลาด: {exc}", level="error", component="ONNXExporter")
        return False
    finally:
        if temp_exp_dir is not None and temp_exp_dir.exists():
            shutil.rmtree(temp_exp_dir, ignore_errors=True)


def _clean_user_path(raw: str) -> Path:
    cleaned = raw.strip().strip('"').strip("'").rstrip("\\/")
    candidate = Path(cleaned)
    if not candidate.is_absolute() and not candidate.exists():
        script_relative = SCRIPT_DIR / candidate
        if script_relative.exists():
            return script_relative.resolve()
    return candidate.resolve()


def interactive_menu(base_dir: Path, force_cpu: bool = False) -> int:
    """แสดงเมนูเลือกไฟล์ .ckpt กรณีไม่ได้ลากไฟล์หรือส่งพาร์ธเข้ามาโดยตรง"""
    while True:
        print("\n==========================================================================", flush=True)
        print("  DELTA SYNTH - Local CKPT to ONNX Exporter Menu (v1.5.0)", flush=True)
        print("==========================================================================", flush=True)
        ckpt_files = scan_ckpt_files(base_dir)

        if ckpt_files:
            print(f"พบไฟล์ .ckpt ภายในโฟลเดอร์งานจำนวน {len(ckpt_files)} ไฟล์:", flush=True)
            for idx, file_path in enumerate(ckpt_files, start=1):
                rel_path = file_path.relative_to(base_dir) if file_path.is_relative_to(base_dir) else file_path
                size_mb = file_path.stat().st_size / (1024 * 1024)
                print(f"  [{idx}] {rel_path} ({size_mb:.1f} MB)", flush=True)
        else:
            print("[INFO] ไม่พบไฟล์ .ckpt ในโฟลเดอร์ปัจจุบัน", flush=True)

        print("\n  [P] วางพาร์ธ (Path) ของไฟล์ .ckpt หรือโฟลเดอร์ด้วยตนเอง", flush=True)
        print("  [0] ออกจากโปรแกรม", flush=True)
        choice = input("\nเลือกหมายเลขรายการที่ต้องการทำรายการ : ").strip()

        if choice == "0":
            print("[INFO] ออกจากโปรแกรมเรียบร้อยแล้ว", flush=True)
            return 0

        if choice.lower() == "p":
            raw_path = input("วางพาร์ธไฟล์ .ckpt หรือโฟลเดอร์ที่ต้องการ : ")
            if not raw_path.strip():
                continue
            resolved_list = _resolve_target_ckpts(_clean_user_path(raw_path))
            if not resolved_list:
                return 1
            success = all(export_ckpt_to_onnx(p, force_cpu=force_cpu) for p in resolved_list)
            return 0 if success else 1

        if choice.isdigit():
            selected_idx = int(choice)
            if 1 <= selected_idx <= len(ckpt_files):
                success = export_ckpt_to_onnx(ckpt_files[selected_idx - 1], force_cpu=force_cpu)
                return 0 if success else 1

        print("[WARNING] ตัวเลือกไม่ถูกต้อง กรุณาลองใหม่อีกครั้ง", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="DELTA SYNTH Local CKPT to ONNX Exporter")
    parser.add_argument("ckpt_parts", nargs="*", help="Path to .ckpt file or directory")
    parser.add_argument("--mode", choices=["acoustic", "variance"], default=None, help="Force model type")
    parser.add_argument("--all", action="store_true", help="Export all .ckpt files when target is a directory")
    parser.add_argument("--cpu", action="store_true", help="Force CPU FP32 export (safe for low-VRAM GPUs)")
    args = parser.parse_args()

    if args.ckpt_parts:
        raw_arg = " ".join(args.ckpt_parts)
        target_path = _clean_user_path(raw_arg)
        print(f"[AUTO-MODE] รับพาร์ธเป้าหมายอัตโนมัติ: {target_path}", flush=True)
        resolved_ckpts = _resolve_target_ckpts(target_path, export_all_in_dir=args.all)
        if not resolved_ckpts:
            return 1
        all_ok = all(
            export_ckpt_to_onnx(ckpt_file, forced_mode=args.mode, force_cpu=args.cpu)
            for ckpt_file in resolved_ckpts
        )
        return 0 if all_ok else 1

    return interactive_menu(SCRIPT_DIR, force_cpu=args.cpu)


if __name__ == "__main__":
    sys.exit(main())