# ==============================================================================
# File: dt_model_metadata.py
# Path: DiffSinger\dt_modules\dt_model_metadata.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.1
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# ชื่อไฟล์โค้ด (File Name): dt_model_metadata.py
# เวอร์ชั่นโค้ด (Version): 1.0
# วันที่สร้าง/อัปเดต (Date): 6 พฤศจิกายน 2569 (November 6, 2026)
# ตำแหน่งที่วางไฟล์ (File Path): dt_modules/dt_model_metadata.py (หรือโฟลเดอร์หลักของ Thai_RVC_WebUI_v1 / DiffSinger)
# หน้าที่ (Responsibility): ระบบฝัง อ่าน และตรวจสอบความถูกต้องของข้อมูลเครดิต (Metadata & SHA-256 Integrity)
#                         สำหรับไฟล์โมเดลเสียงสังเคราะห์ AI ตระกูล .pth (RVC/PyTorch) และ .onnx (DiffSinger/OpenUtau)
# เครดิตผู้สร้าง (Credits):
#   Made And Checked By DELTA SYNTH & All Agentic AI
#   Original by DELTA SYNTH (Founders & Core Team: Ayanami Hikaru, SUN, Kochujang, Guren Kani, Thitiya Anantanetr)

import os
import sys
import json
import time
import shutil
import hashlib
import argparse
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

# ตั้งค่าการแสดงผลภาษาไทยบนคอนโซลของ Windows ให้สมบูรณ์แบบ
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# ค่าคงที่และมาตรฐานข้อมูลเครดิตของ DELTA SYNTH (Standard Constants)
METADATA_KEY = "delta_synth_metadata"
SCHEMA_VERSION = "1.0"
DEFAULT_CREATOR_CREDIT = "Made And Checked By DELTA SYNTH & All Agentic AI"
DEFAULT_STUDIO = "DELTA SYNTH"
SECRET_SALT = "DELTA_SYNTH_OFFICIAL_VERIFICATION_SALT_2026"


def print_banner() -> None:
    """แสดงหัวข้อโปรแกรมแบบสองภาษา (Bilingual UI Banner)"""
    print("=" * 78)
    print(" 🛡️  DELTA SYNTH - AI Model Metadata & Attribution Manager v1.0")
    print(" 🛡️  ระบบจัดการและตรวจสอบข้อมูลเครดิตในไฟล์โมเดล (.pth / .onnx)")
    print(" ✨  " + DEFAULT_CREATOR_CREDIT)
    print("=" * 78)


def generate_signature(payload: Dict[str, Any]) -> str:
    """
    คำนวณรหัสตรวจสอบความถูกต้อง (SHA-256 Checksum Signature)
    เพื่อป้องกันการแอบอ้างหรือแก้ไขชื่อผู้ให้เสียงและเครดิตผู้สร้างโดยไม่ได้รับอนุญาต
    """
    data_to_sign = {k: v for k, v in payload.items() if k != "signature_sha256"}
    serialized = json.dumps(data_to_sign, sort_keys=True, ensure_ascii=False)
    raw_string = f"{serialized}|{SECRET_SALT}"
    return hashlib.sha256(raw_string.encode("utf-8")).hexdigest()


def build_metadata_dict(
    character_name: str,
    voice_provider: str,
    original_owner: str,
    model_type: str,
    version: str = "1.0",
    license_notes: str = "Strict credit attribution required. Unauthorized claiming of unowned designs or voices is strictly prohibited."
) -> Dict[str, Any]:
    """สร้างโครงสร้างข้อมูล Metadata มาตรฐานของ DELTA SYNTH"""
    voice_provider_clean = voice_provider.strip() if voice_provider and voice_provider.strip() else "ไม่ได้ระบุ (Unspecified)"
    original_owner_clean = original_owner.strip() if original_owner and original_owner.strip() else DEFAULT_STUDIO

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "studio": DEFAULT_STUDIO,
        "creator_credit": DEFAULT_CREATOR_CREDIT,
        "original_credit": f"Original by {original_owner_clean}",
        "character_name": character_name.strip() if character_name.strip() else "Unknown Character",
        "voice_provider": voice_provider_clean,
        "model_architecture": model_type.strip(),
        "model_version": version.strip(),
        "embedded_timestamp": now_iso,
        "license_policy": license_notes
    }
    payload["signature_sha256"] = generate_signature(payload)
    return payload


def verify_metadata_dict(payload: Dict[str, Any]) -> Tuple[bool, str]:
    """
    ตรวจสอบความถูกต้องของข้อมูล Metadata ที่อ่านได้จากไฟล์โมเดล
    คืนค่า (สถานะความถูกต้อง, ข้อความอธิบายสองภาษา)
    """
    if not isinstance(payload, dict):
        return False, "❌ โครงสร้างข้อมูลไม่ถูกต้อง (Invalid metadata dictionary format)"

    required_fields = ["studio", "creator_credit", "original_credit", "voice_provider", "signature_sha256"]
    for field in required_fields:
        if field not in payload:
            return False, f"❌ ข้อมูลสำคัญสูญหาย: {field} (Missing required field: {field})"

    if payload.get("creator_credit") != DEFAULT_CREATOR_CREDIT:
        return False, "⚠️ เครดิตผู้สร้างไม่ตรงตามมาตรฐานของ DELTA SYNTH (Creator credit mismatch)"

    expected_sig = generate_signature(payload)
    actual_sig = payload.get("signature_sha256", "")

    if expected_sig != actual_sig:
        return False, "❌ ลายเซ็นดิจิทัลไม่ตรงกัน! ข้อมูลเครดิตอาจถูกดัดแปลงแก้ไข (Signature verification failed - Tampering detected)"

    return True, "✅ ข้อมูลเครดิตสมบูรณ์และถูกต้อง 100% ตามมาตรฐาน DELTA SYNTH (Verified & Authentic)"


# ส่วนจัดการไฟล์ PyTorch / RVC (.pth)
def embed_pth_metadata(file_path: str, metadata: Dict[str, Any], create_backup: bool = False) -> Tuple[bool, str]:
    """ฝังข้อมูล Metadata ลงในไฟล์ .pth อย่างปลอดภัยโดยใช้ระบบ Atomic Save ป้องกันไฟล์เสีย"""
    try:
        import torch
    except ImportError:
        return False, "❌ ไม่พบไลบรารี PyTorch (torch) ในสภาพแวดล้อมปัจจุบัน (PyTorch is not installed)"

    if not os.path.isfile(file_path):
        return False, f"❌ ไม่พบไฟล์เป้าหมาย (File not found): {file_path}"

    temp_path = f"{file_path}.tmp_delta"
    try:
        if create_backup:
            shutil.copy2(file_path, f"{file_path}.bak")

        # โหลดโมเดลลงบน CPU เพื่อประหยัด VRAM และรองรับทุกเครื่อง
        checkpoint = torch.load(file_path, map_location="cpu", weights_only=False)

        if not isinstance(checkpoint, dict):
            return False, "❌ โครงสร้างภายในไฟล์ .pth ไม่ใช่ Dictionary จึงไม่สามารถฝังข้อมูลเพิ่มเติมได้ (Unsupported .pth structure)"

        # ฝังข้อมูลลงในคีย์เฉพาะโดยไม่กระทบ Weight หรือพารามิเตอร์เดิมของ RVC
        checkpoint[METADATA_KEY] = metadata
        checkpoint["info"] = (
            f"{metadata['character_name']} | Voice Provider: {metadata['voice_provider']} | "
            f"{metadata['creator_credit']} | {metadata['original_credit']}"
        )

        # บันทึกลงไฟล์ชั่วคราวก่อน แล้วจึงสลับชื่อไฟล์ (Atomic Replace) เพื่อป้องกันปัญหาไฟล์ล็อกหรือพังกลางคัน
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, file_path)

        return True, f"✅ ฝังข้อมูลเครดิตลงในไฟล์ .pth สำเร็จเรียบร้อย (Successfully embedded metadata into {os.path.basename(file_path)})"

    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        return False, f"❌ เกิดข้อผิดพลาดในการบันทึกไฟล์ .pth (Error saving .pth): {str(e)}"


def read_pth_metadata(file_path: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """อ่านข้อมูล Metadata จากไฟล์ .pth"""
    try:
        import torch
    except ImportError:
        return None, "❌ ไม่พบไลบรารี PyTorch (torch) ในสภาพแวดล้อมปัจจุบัน (PyTorch is not installed)"

    if not os.path.isfile(file_path):
        return None, f"❌ ไม่พบไฟล์ (File not found): {file_path}"

    try:
        checkpoint = torch.load(file_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and METADATA_KEY in checkpoint:
            return checkpoint[METADATA_KEY], "✅ พบข้อมูลเครดิตของ DELTA SYNTH ในไฟล์ .pth (Metadata found)"
        return None, "⚠️ ไม่พบข้อมูลเครดิต DELTA SYNTH ในไฟล์ .pth นี้ (No DELTA SYNTH metadata found in this .pth file)"
    except Exception as e:
        return None, f"❌ ไม่สามารถอ่านไฟล์ .pth ได้ (Failed to read .pth): {str(e)}"


# ส่วนจัดการไฟล์ ONNX / DiffSinger / OpenUtau (.onnx)
def embed_onnx_metadata(file_path: str, metadata: Dict[str, Any], create_backup: bool = False) -> Tuple[bool, str]:
    """ฝังข้อมูล Metadata ลงในส่วน metadata_props ของไฟล์ .onnx โดยไม่กระทบกราฟการคำนวณ"""
    try:
        import onnx
    except ImportError:
        return False, "❌ ไม่พบไลบรารี ONNX ในสภาพแวดล้อมปัจจุบัน กรุณาติดตั้งด้วย pip install onnx (ONNX library is not installed)"

    if not os.path.isfile(file_path):
        return False, f"❌ ไม่พบไฟล์เป้าหมาย (File not found): {file_path}"

    temp_path = f"{file_path}.tmp_delta"
    try:
        if create_backup:
            shutil.copy2(file_path, f"{file_path}.bak")

        model = onnx.load(file_path)

        # ตั้งค่ามาตรฐานระดับหัวไฟล์ของ ONNX
        model.producer_name = DEFAULT_STUDIO
        model.producer_version = metadata.get("model_version", "1.0")
        model.doc_string = f"{metadata['creator_credit']} | {metadata['original_credit']}"

        # แปลงเป็น Dictionary เพื่ออัปเดตค่าเดิมโดยไม่ให้เกิดคีย์ซ้ำซ้อน
        existing_props = {entry.key: entry.value for entry in model.metadata_props}
        existing_props[METADATA_KEY] = json.dumps(metadata, ensure_ascii=False)
        existing_props["character_name"] = metadata["character_name"]
        existing_props["voice_provider"] = metadata["voice_provider"]
        existing_props["creator_credit"] = metadata["creator_credit"]
        existing_props["original_credit"] = metadata["original_credit"]

        # ล้างค่าเก่าและบันทึกค่าใหม่ที่จัดระเบียบแล้วกลับเข้าไป
        del model.metadata_props[:]
        for k, v in existing_props.items():
            meta_entry = model.metadata_props.add()
            meta_entry.key = str(k)
            meta_entry.value = str(v)

        onnx.save(model, temp_path)
        os.replace(temp_path, file_path)

        return True, f"✅ ฝังข้อมูลเครดิตลงในไฟล์ .onnx สำเร็จเรียบร้อย (Successfully embedded metadata into {os.path.basename(file_path)})"

    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        return False, f"❌ เกิดข้อผิดพลาดในการบันทึกไฟล์ .onnx (Error saving .onnx): {str(e)}"


def read_onnx_metadata(file_path: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """อ่านข้อมูล Metadata จากไฟล์ .onnx"""
    try:
        import onnx
    except ImportError:
        return None, "❌ ไม่พบไลบรารี ONNX ในสภาพแวดล้อมปัจจุบัน (ONNX library is not installed)"

    if not os.path.isfile(file_path):
        return None, f"❌ ไม่พบไฟล์ (File not found): {file_path}"

    try:
        model = onnx.load(file_path, load_external_data=False)
        props = {entry.key: entry.value for entry in model.metadata_props}
        if METADATA_KEY in props:
            parsed = json.loads(props[METADATA_KEY])
            return parsed, "✅ พบข้อมูลเครดิตของ DELTA SYNTH ในไฟล์ .onnx (Metadata found)"
        return None, "⚠️ ไม่พบข้อมูลเครดิต DELTA SYNTH ในไฟล์ .onnx นี้ (No DELTA SYNTH metadata found in this .onnx file)"
    except Exception as e:
        return None, f"❌ ไม่สามารถอ่านไฟล์ .onnx ได้ (Failed to read .onnx): {str(e)}"


# ฟังก์ชันรวมศูนย์สำหรับการประมวลผลไฟล์และโฟลเดอร์ (Unified Dispatcher)
def collect_model_files(target_path: str) -> List[str]:
    """รวบรวมไฟล์ .pth และ .onnx ทั้งหมดจากพาธที่ระบุ (รองรับทั้งไฟล์เดี่ยวและโฟลเดอร์)"""
    target_path = os.path.abspath(target_path.strip('"').strip("'"))
    found_files: List[str] = []

    if os.path.isfile(target_path):
        ext = os.path.splitext(target_path)[1].lower()
        if ext in (".pth", ".onnx"):
            found_files.append(target_path)
    elif os.path.isdir(target_path):
        for root, _, files in os.walk(target_path):
            for file in sorted(files):
                ext = os.path.splitext(file)[1].lower()
                # ข้ามไฟล์เช็คพอยต์ระบบชั่วคราวของ RVC เช่น G_2333333.pth หรือ D_2333333.pth หากต้องการเน้นเฉพาะโมเดลใช้งานจริง
                if ext in (".pth", ".onnx"):
                    found_files.append(os.path.join(root, file))
    return found_files


def inspect_and_verify_file(file_path: str) -> bool:
    """ตรวจสอบและแสดงผลข้อมูลเครดิตของไฟล์โมเดลอย่างละเอียด"""
    ext = os.path.splitext(file_path)[1].lower()
    print("-" * 78)
    print(f"📄 ไฟล์ (File): {os.path.basename(file_path)}")
    print(f"📂 ตำแหน่ง (Path): {file_path}")

    if ext == ".pth":
        metadata, msg = read_pth_metadata(file_path)
    elif ext == ".onnx":
        metadata, msg = read_onnx_metadata(file_path)
    else:
        print(f"⚠️ ข้ามไฟล์ที่ไม่รองรับ (Unsupported extension): {ext}")
        return False

    print(f"🔎 สถานะการอ่าน (Read Status): {msg}")
    if not metadata:
        return False

    is_valid, verify_msg = verify_metadata_dict(metadata)
    print(f"🛡️ ผลการตรวจสอบลายเซ็น (Integrity Status): {verify_msg}")
    print("\n📋 รายละเอียดข้อมูลเครดิตที่ฝังอยู่ (Embedded Attribution Details):")
    print(f"   • สตูดิโอ (Studio)           : {metadata.get('studio', '-')}")
    print(f"   • เครดิตผู้สร้าง (Creator)     : {metadata.get('creator_credit', '-')}")
    print(f"   • เจ้าของต้นฉบับ (Original)    : {metadata.get('original_credit', '-')}")
    print(f"   • ชื่อตัวละคร (Character)      : {metadata.get('character_name', '-')}")
    print(f"   • ผู้ให้เสียง (Voice Provider) : {metadata.get('voice_provider', '-')}")
    print(f"   • ประเภทโมเดล (Architecture) : {metadata.get('model_architecture', '-')}")
    print(f"   • เวอร์ชั่นโมเดล (Version)     : {metadata.get('model_version', '-')}")
    print(f"   • วันที่ฝังข้อมูล (Timestamp)    : {metadata.get('embedded_timestamp', '-')}")
    print(f"   • รหัสลายเซ็น (SHA-256)      : {metadata.get('signature_sha256', '-')[:32]}...")
    return is_valid


def embed_metadata_to_file(
    file_path: str,
    character_name: str,
    voice_provider: str,
    original_owner: str,
    version: str = "1.0",
    create_backup: bool = False
) -> bool:
    """ฝังข้อมูลเครดิตลงในไฟล์และตรวจสอบความถูกต้องซ้ำทันทีหลังบันทึก"""
    ext = os.path.splitext(file_path)[1].lower()
    model_arch = "RVC / PyTorch (.pth)" if ext == ".pth" else "DiffSinger / OpenUtau (.onnx)"

    metadata = build_metadata_dict(
        character_name=character_name,
        voice_provider=voice_provider,
        original_owner=original_owner,
        model_type=model_arch,
        version=version
    )

    if ext == ".pth":
        success, msg = embed_pth_metadata(file_path, metadata, create_backup=create_backup)
    elif ext == ".onnx":
        success, msg = embed_onnx_metadata(file_path, metadata, create_backup=create_backup)
    else:
        print(f"⚠️ ข้ามไฟล์ที่ไม่รองรับ (Unsupported extension): {file_path}")
        return False

    print(msg)
    if success:
        # ตรวจสอบย้อนกลับทันทีเพื่อยืนยันมาตรฐาน Zero-Defect
        return inspect_and_verify_file(file_path)
    return False


# โหมดโต้ตอบกับผู้ใช้ (Interactive CLI สำหรับใช้งานคู่กับ Drag-and-Drop .bat)
def interactive_session(initial_target: Optional[str] = None) -> None:
    """หน้าต่างโต้ตอบภาษาไทย-อังกฤษ สำหรับใช้งานง่ายผ่านการลากวางโฟลเดอร์หรือไฟล์"""
    print_banner()
    target = initial_target

    while True:
        if not target:
            print("\n📥 กรุณาลากไฟล์โมเดล (.pth / .onnx) หรือโฟลเดอร์มาวางที่นี่ (หรือพิมพ์ Q เพื่อออก):")
            user_in = input("   Path > ").strip()
            if user_in.lower() in ("q", "quit", "exit"):
                print("👋 ปิดการทำงานเรียบร้อย ขอบคุณที่ใช้ระบบของ DELTA SYNTH ครับ (Goodbye!)")
                break
            target = user_in

        files = collect_model_files(target)
        if not files:
            print(f"\n⚠️ ไม่พบไฟล์โมเดล (.pth หรือ .onnx) ในตำแหน่ง: {target}")
            target = None
            continue

        print(f"\n📂 พบไฟล์โมเดลที่รองรับทั้งหมด {len(files)} ไฟล์ (Found {len(files)} model file(s)):")
        for idx, f in enumerate(files, 1):
            print(f"   [{idx}/{len(files)}] {os.path.basename(f)}")

        print("\n🔧 กรุณาเลือกรายการที่ต้องการดำเนินการ (Select an action):")
        print("   [1] 🔍 ตรวจสอบข้อมูลเครดิตและความถูกต้องของไฟล์ (Inspect & Verify Metadata)")
        print("   [2] ✍️  ฝังข้อมูลเครดิต DELTA SYNTH ลงในไฟล์โมเดล (Embed / Update Metadata)")
        print("   [3] 🔄 เปลี่ยนไฟล์หรือโฟลเดอร์เป้าหมายใหม่ (Change Target Path)")
        print("   [Q] 🚪 ออกจากโปรแกรม (Exit)")

        choice = input("\n👉 เลือกเมนู (Select 1/2/3/Q): ").strip().lower()

        if choice == "1":
            start_time = time.time()
            valid_count = 0
            for idx, f in enumerate(files, 1):
                print(f"\n⏳ กำลังตรวจสอบไฟล์ที่ [{idx}/{len(files)}]...")
                if inspect_and_verify_file(f):
                    valid_count += 1
            elapsed = int(time.time() - start_time)
            mm, ss = divmod(elapsed, 60)
            print("=" * 78)
            print(f"📊 สรุปผลการตรวจสอบ (Verification Summary): ผ่านการตรวจสอบ {valid_count}/{len(files)} ไฟล์ | ใช้เวลา {mm:02d}:{ss:02d}")
            print("=" * 78)

        elif choice == "2":
            print("\n📝 กรอกรายละเอียดเครดิตที่ต้องการฝังลงในโมเดล (เว้นว่างเพื่อใช้ค่าเริ่มต้น):")
            char_name = input("   • ชื่อตัวละคร/ชื่อโมเดล (Character/Model Name) [เช่น Ayanami Hikaru / Helen]: ").strip()
            if not char_name:
                char_name = "DELTA SYNTH Official Voicebank"

            vp_name = input("   • ชื่อผู้ให้เสียง (Voice Provider) [เว้นว่างหาก 'ไม่ได้ระบุ' เช่น กรณีของ Helen]: ").strip()
            if not vp_name:
                vp_name = "ไม่ได้ระบุ (Unspecified)"

            orig_owner = input("   • ชื่อเจ้าของต้นฉบับ (Original by ...) [ค่าเริ่มต้น: DELTA SYNTH]: ").strip()
            if not orig_owner:
                orig_owner = DEFAULT_STUDIO

            ver_str = input("   • เวอร์ชั่นของโมเดล (Model Version) [ค่าเริ่มต้น: 1.0]: ").strip()
            if not ver_str:
                ver_str = "1.0"

            backup_ans = input("   • ต้องการสำรองไฟล์เดิมเป็น .bak ก่อนเขียนทับหรือไม่? (y/N): ").strip().lower()
            do_backup = backup_ans in ("y", "yes")

            start_time = time.time()
            success_count = 0
            for idx, f in enumerate(files, 1):
                print("\n" + "=" * 78)
                print(f"🚀 กำลังประมวลผลไฟล์ที่ [{idx}/{len(files)}]: {os.path.basename(f)}")
                if embed_metadata_to_file(
                    file_path=f,
                    character_name=char_name,
                    voice_provider=vp_name,
                    original_owner=orig_owner,
                    version=ver_str,
                    create_backup=do_backup
                ):
                    success_count += 1

            elapsed = int(time.time() - start_time)
            mm, ss = divmod(elapsed, 60)
            print("\n" + "=" * 78)
            print(f"🎉 สรุปผลการฝังข้อมูลเครดิต (Embedding Summary): สำเร็จ {success_count}/{len(files)} ไฟล์ | ใช้เวลา {mm:02d}:{ss:02d}")
            print("=" * 78)

        elif choice == "3":
            target = None
            continue
        elif choice in ("q", "quit", "exit"):
            print("👋 ปิดการทำงานเรียบร้อย ขอบคุณที่ใช้ระบบของ DELTA SYNTH ครับ (Goodbye!)")
            break
        else:
            print("⚠️ กรุณาเลือกเมนูที่ถูกต้อง (Invalid selection, please choose 1, 2, 3, or Q)")

        # รอรับโฟลเดอร์หรือไฟล์ชุดถัดไปได้ทันทีโดยไม่ต้องปิดหน้าต่าง
        print("\n💡 คุณสามารถทำรายการต่อสำหรับไฟล์ชุดเดิม หรือกด [3] เพื่อลากโฟลเดอร์ใหม่เข้ามาได้เลยครับ")


# จุดเริ่มต้นการทำงานของสคริปต์ (Main Entry Point)
def main() -> None:
    parser = argparse.ArgumentParser(
        description="DELTA SYNTH - AI Model Metadata & Attribution Manager (.pth / .onnx)"
    )
    parser.add_argument("target", nargs="?", default=None, help="Target model file (.pth/.onnx) or folder path")
    parser.add_argument("--mode", choices=["embed", "verify", "interactive"], default="interactive", help="Operation mode")
    parser.add_argument("--character", default="DELTA SYNTH Voicebank", help="Character or Voicebank name")
    parser.add_argument("--provider", default="ไม่ได้ระบุ (Unspecified)", help="Voice provider attribution")
    parser.add_argument("--original", default=DEFAULT_STUDIO, help="Original owner name for 'Original by ...'")
    parser.add_argument("--version", default="1.0", help="Model version string")
    parser.add_argument("--backup", action="store_true", help="Create a .bak backup file before modifying")

    args = parser.parse_args()

    if args.mode == "interactive":
        interactive_session(args.target)
        return

    if not args.target:
        print("❌ กรุณาระบุพาธของไฟล์หรือโฟลเดอร์เป้าหมาย (Target path is required for CLI mode)")
        sys.exit(1)

    files = collect_model_files(args.target)
    if not files:
        print(f"⚠️ ไม่พบไฟล์ .pth หรือ .onnx ในตำแหน่ง: {args.target}")
        sys.exit(1)

    print_banner()
    if args.mode == "verify":
        valid_total = sum(1 for f in files if inspect_and_verify_file(f))
        print("=" * 78)
        print(f"📊 ตรวจสอบผ่านทั้งหมด {valid_total}/{len(files)} ไฟล์ (Verified {valid_total}/{len(files)} files)")
        sys.exit(0 if valid_total == len(files) else 2)

    elif args.mode == "embed":
        success_total = sum(
            1 for f in files
            if embed_metadata_to_file(
                file_path=f,
                character_name=args.character,
                voice_provider=args.provider,
                original_owner=args.original,
                version=args.version,
                create_backup=args.backup
            )
        )
        print("=" * 78)
        print(f"🎉 ฝังข้อมูลเครดิตสำเร็จทั้งหมด {success_total}/{len(files)} ไฟล์ (Embedded {success_total}/{len(files)} files)")
        sys.exit(0 if success_total == len(files) else 2)


if __name__ == "__main__":
    main()