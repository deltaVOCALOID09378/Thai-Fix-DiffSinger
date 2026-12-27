#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 09/12/2026 CE (09/12/2569 BE)
# 2. File     : inspect_pretrain_ckpt.py
# 3. Version  : 1.0
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
#               Original by Patiphat Wongyai (Delta)
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\scripts\inspect_pretrain_ckpt.py
# 6. Changes  :
#    - [v1.0] Inspect DiffSinger Pretrain .ckpt state_dict & hyper_parameters to
#             auto-detect predict_energy, predict_breathiness, use_stretch_embed, etc.
# ==============================================================================

import sys
import warnings
from pathlib import Path
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# จับคู่พารามิเตอร์ใน config กับชื่อเลเยอร์ที่ปรากฏจริงใน state_dict ของ DiffSinger
FEATURE_LAYER_MAP = {
    "predict_dur": ("dur_predictor",),
    "predict_pitch": ("f0_predictor", "pitch_predictor"),
    "predict_energy": ("energy_predictor",),
    "predict_breathiness": ("breathiness_predictor",),
    "predict_tension": ("tension_predictor",),
    "predict_voicing": ("voicing_predictor",),
    "use_stretch_embed": ("stretch_embed",),
    "use_spk_id": ("spk_embed",),
    "use_lang_id": ("lang_embed",),
    "use_energy_embed": ("energy_embed",),
    "use_breathiness_embed": ("breathiness_embed",),
    "use_tension_embed": ("tension_embed",),
    "use_voicing_embed": ("voicing_embed",),
    "use_key_shift_embed": ("key_shift_embed",),
    "use_speed_embed": ("speed_embed",),
}


def safe_load_ckpt(ckpt_path: Path) -> dict:
    try:
        return torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(ckpt_path), map_location="cpu")


def inspect_ckpt(ckpt_path: Path) -> None:
    if not ckpt_path.is_file():
        print(f"[ERROR] ไม่พบไฟล์: {ckpt_path}")
        return

    print("=" * 72)
    print(f"File : {ckpt_path.name} ({ckpt_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print("=" * 72)

    data = safe_load_ckpt(ckpt_path)
    if not isinstance(data, dict):
        print(f"[WARN] โครงสร้างไฟล์ไม่ใช่ dict (type={type(data)})")
        return

    print(f"Top-level keys : {list(data.keys())}")
    if "global_step" in data:
        print(f"Global Step    : {data['global_step']}")

    state_dict = data.get("state_dict", data)
    hparams = data.get("hyper_parameters", {}) if isinstance(data.get("hyper_parameters"), dict) else {}
    layer_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []

    # 1. สรุปค่า Config ที่ตรวจพบจาก state_dict และ hyper_parameters
    print("\n--- [แนะนำการตั้งค่าใน variance_config.yaml] ---")
    for cfg_key, patterns in FEATURE_LAYER_MAP.items():
        matched_layers = [k for k in layer_keys if any(p in k for p in patterns)]
        detected_by_weight = len(matched_layers) > 0
        hp_val = hparams.get(cfg_key, None)

        final_val = hp_val if hp_val is not None else detected_by_weight
        yaml_bool = "true" if final_val else "false"
        source_note = f"(hparams={hp_val}, layers={len(matched_layers)})" if hp_val is not None else f"(layers={len(matched_layers)})"
        print(f"{cfg_key}: {yaml_bool:<6}  # {source_note}")

    # 2. ตรวจสอบขนาด Embedding สำคัญ (เช่น hidden_size, จำนวนคำศัพท์, จำนวนผู้พูด)
    print("\n--- [ขนาด Tensor สำคัญในโมเดล] ---")
    for k in layer_keys:
        if any(tag in k for tag in ("txt_embed", "spk_embed", "lang_embed", "stretch_embed", "f0_predictor", "energy_predictor", "breathiness_predictor")):
            val = state_dict[k]
            if hasattr(val, "shape"):
                print(f"  {k:<45} -> {tuple(val.shape)}")

    # 3. แสดงกลุ่มโมดูลหลักทั้งหมดใน state_dict
    prefixes = sorted({k.split(".")[1] if k.startswith("model.") and "." in k else k.split(".")[0] for k in layer_keys})
    print(f"\n--- [กลุ่มโมดูลทั้งหมด ({len(prefixes)} กลุ่ม)] ---")
    print("  " + ", ".join(prefixes))
    print("=" * 72)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raw = input("ลากไฟล์ .ckpt มาวางหรือพิมพ์พาธไฟล์: ").strip().strip('"').strip("'")
    else:
        raw = sys.argv[1].strip().strip('"').strip("'")
    inspect_ckpt(Path(raw))