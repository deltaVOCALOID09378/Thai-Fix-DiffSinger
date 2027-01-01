# -*- coding: utf-8 -*-
# ==============================================================================
# File Name   : export.py
# Version     : 2.2.1 (Zero-Click Argparse, Windows UTF-8 Safe, Nested-Exp .emb Safe, PyTorch 2.6)
# Location    : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\scripts\export.py
# Function    : DiffSinger ONNX Exporter with .emb, dsconfig.yaml, VRAM Safety & Bilingual Alerts
# Credits     : Made And Checked By DELTA SYNTH & All Agentic AI
#               Original by DiffSinger Project & Patiphat Wongyai (Delta)
# ==============================================================================

import argparse
import gc
import os
import pathlib
import re
import shutil
import sys
import traceback
import warnings
from typing import List, Optional

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _configure_console_utf8() -> None:
    """ป้องกัน UnicodeEncodeError เมื่อแสดงข้อความภาษาไทยบน Windows cmd.exe / PowerShell"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_configure_console_utf8()

root_dir = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(root_dir)
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import torch
import yaml
from utils import safe_torch_load

_ORIGINAL_TORCH_LOAD = torch.load


def _patched_torch_load(f, *args, **kwargs):
    """รองรับการโหลดไฟล์ .ckpt บน PyTorch 2.6+ โดยไม่ติด weights_only=True"""
    if not args and set(kwargs.keys()).issubset({"map_location"}):
        return safe_torch_load(f, map_location=kwargs.get("map_location", "cpu"))
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    try:
        return _ORIGINAL_TORCH_LOAD(f, *args, **kwargs)
    except TypeError:
        kwargs.pop("weights_only", None)
        return _ORIGINAL_TORCH_LOAD(f, *args, **kwargs)


torch.load = _patched_torch_load

from utils.hparams import hparams, set_hparams

try:
    from ds_notifier import DiffSingerNotificationHub
except Exception:
    class DiffSingerNotificationHub:
        @classmethod
        def alert(cls, msg_th, msg_en="", level="info", component="ONNXExporter", **kwargs):
            print(f"[{level.upper()}] [{component}] {msg_th}", flush=True)
            return msg_th

        @classmethod
        def step(cls, step_no, total_steps, msg_th, msg_en="", component="ONNXExporter", **kwargs):
            print(f"[STEP {step_no}/{total_steps}] [{component}] {msg_th}", flush=True)
            return msg_th


def _resolve_export_device() -> torch.device:
    """เลือกอุปกรณ์ประมวลผลที่เสถียรที่สุดสำหรับการ Trace กราฟ PyTorch -> ONNX"""
    cpu_threads = max(1, os.cpu_count() or 2)
    torch.set_num_threads(cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    os.environ["ORT_DIRECTML_DEVICE_ID"] = "0"

    if torch.cuda.is_available():
        return torch.device("cuda")

    if os.name == "nt":
        try:
            import torch_directml
            if torch_directml.is_available():
                dml_name = torch_directml.device_name(0)
                DiffSingerNotificationHub.alert(
                    f"ตรวจพบระบบเร่งความเร็ว {dml_name} (DirectML) + CPU {cpu_threads} เธรด สำหรับตรวจสอบ ONNX",
                    f"Detected {dml_name} (DirectML) + {cpu_threads}-thread CPU",
                    level="info",
                    component="ONNXExporter",
                    show_toast=False,
                )
        except Exception:
            pass

    return torch.device("cpu")


def _safe_torch_load(ckpt_path: pathlib.Path):
    """โหลดไฟล์ .ckpt อย่างปลอดภัย"""
    return _patched_torch_load(str(ckpt_path), map_location="cpu")


def _find_local_dict(raw_val: str, exp_dir: pathlib.Path) -> Optional[str]:
    """ค้นหาไฟล์พจนานุกรมในเครื่องเมื่อพาร์ธเดิมใน config.yaml ชี้ไปยังเครื่องอื่น"""
    dict_path = pathlib.Path(str(raw_val))
    if dict_path.is_file():
        return str(dict_path)

    base_name = pathlib.Path(str(raw_val).replace("\\", "/")).name
    candidates = [
        exp_dir / base_name,
        root_dir / "dictionaries" / base_name,
        exp_dir / "dictionary.txt",
        exp_dir / "dsdict.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _sync_local_hparams(exp_name: str) -> None:
    """ซิงก์ work_dir และพาร์ธพจนานุกรมใน hparams ให้ตรงกับเครื่องปัจจุบันเสมอ"""
    exp_dir = root_dir / "checkpoints" / exp_name
    hparams["work_dir"] = str(exp_dir)

    for dict_key in ("dictionary", "dsdict"):
        raw_val = hparams.get(dict_key)
        if raw_val:
            resolved = _find_local_dict(str(raw_val), exp_dir)
            if resolved and resolved != str(raw_val):
                hparams[dict_key] = resolved
                print(f"| synced {dict_key} path -> {resolved}", flush=True)

    dicts_map = hparams.get("dictionaries")
    if isinstance(dicts_map, dict):
        for lang_key, raw_val in list(dicts_map.items()):
            if raw_val:
                resolved = _find_local_dict(str(raw_val), exp_dir)
                if resolved and resolved != str(raw_val):
                    dicts_map[lang_key] = resolved
                    print(f"| synced dictionaries[{lang_key}] -> {resolved}", flush=True)


def find_exp(exp: str) -> str:
    """ค้นหาโฟลเดอร์โปรเจกต์ภายใน checkpoints (รองรับทั้งโฟลเดอร์ชั้นเดียวและซ้อนหลายชั้น)"""
    norm_exp = exp.replace("\\", "/").strip("/")
    ckpt_root = root_dir / "checkpoints"
    if not (ckpt_root / norm_exp).exists():
        if ckpt_root.is_dir():
            for subdir in ckpt_root.iterdir():
                if not subdir.is_dir():
                    continue
                if subdir.name.startswith(norm_exp):
                    print(f"| match ckpt by prefix: {subdir.name}", flush=True)
                    return subdir.name
        raise argparse.ArgumentTypeError(
            f"There are no matching exp starting with '{norm_exp}' in 'checkpoints' folder. "
            "Please specify '--exp' as the folder name or prefix."
        )
    print(f"| found ckpt by name: {norm_exp}", flush=True)
    return norm_exp


def _non_negative_int(value: str) -> int:
    ival = int(value)
    if ival < 0:
        raise argparse.ArgumentTypeError(f"Checkpoint steps must be >= 0, got {ival}.")
    return ival


def _gender_float(value: str) -> float:
    fval = float(value)
    if not (-1.0 <= fval <= 1.0):
        raise argparse.ArgumentTypeError(f"--freeze_gender must be between -1.0 and 1.0, got {fval}.")
    return fval


def _existing_file_path(value: str) -> pathlib.Path:
    p = pathlib.Path(value).resolve()
    if not p.is_file():
        raise argparse.ArgumentTypeError(f"File does not exist: {p}")
    return p


def _dir_path(value: str) -> pathlib.Path:
    return pathlib.Path(value).resolve()


def _ensure_exp_config_exists(exp_name: str) -> None:
    cfg_path = root_dir / "checkpoints" / exp_name / "config.yaml"
    if not cfg_path.is_file():
        DiffSingerNotificationHub.alert(
            f"ไม่พบไฟล์ config.yaml ในโฟลเดอร์ checkpoints/{exp_name}",
            f"Missing config.yaml in checkpoints/{exp_name}",
            level="error",
            component="ONNXExporter",
        )
        sys.exit(1)


def generate_extra_artifacts(exp_name: str, out_dir: pathlib.Path, ckpt_steps=None, model_type: str = "acoustic"):
    """สร้างไฟล์ dsconfig.yaml และไฟล์ .emb (สำหรับ Multi-speaker) หลังส่งออก ONNX สำเร็จ"""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = root_dir / "checkpoints" / exp_name
    safe_exp_stem = pathlib.Path(exp_name.replace("\\", "/")).name or "singer"

    for dict_name in ("dictionary.txt", "dsdict.yaml"):
        src_dict = exp_dir / dict_name
        dst_dict = out_dir / dict_name
        if src_dict.is_file() and not dst_dict.exists():
            shutil.copy2(str(src_dict), str(dst_dict))

    dsconfig_path = out_dir / "dsconfig.yaml"
    if model_type == "acoustic" and not dsconfig_path.exists():
        DiffSingerNotificationHub.alert(
            f"กำลังสร้างไฟล์โครงสร้าง dsconfig.yaml ที่ {dsconfig_path.name}",
            f"Generating missing dsconfig.yaml at {dsconfig_path}",
            level="info",
            component="ONNXExporter",
            show_toast=False,
        )
        onnx_files = sorted(out_dir.glob("*.onnx"))
        acoustic_onnx_name = onnx_files[0].name if onnx_files else "acoustic.onnx"

        dsconfig = {
            "phonemes": "dictionary.txt",
            "acoustic": acoustic_onnx_name,
            "vocoder": "nsf_hifigan.onnx",
            "hidden_size": hparams.get("hidden_size", 256),
            "use_spk_id": hparams.get("use_spk_id", False),
            "use_energy_embed": hparams.get("use_energy_embed", False),
            "use_breathiness_embed": hparams.get("use_breathiness_embed", False),
            "use_key_shift_embed": hparams.get("use_key_shift_embed", False),
            "use_speed_embed": hparams.get("use_speed_embed", False),
            "use_tension_embed": hparams.get("use_tension_embed", False),
            "use_voicing_embed": hparams.get("use_voicing_embed", False),
        }
        if hparams.get("use_spk_id", False):
            dsconfig["speakers"] = f"{safe_exp_stem}.emb"

        with open(dsconfig_path, "w", encoding="utf-8") as f:
            yaml.dump(dsconfig, f, default_flow_style=False, sort_keys=False)
    elif dsconfig_path.exists():
        print("| dsconfig.yaml already exists.", flush=True)

    if hparams.get("use_spk_id", False):
        emb_path = out_dir / f"{safe_exp_stem}.emb"
        if not emb_path.exists():
            print(f"| Generating missing .emb at {emb_path}", flush=True)
            ckpt_file = None
            if ckpt_steps is not None:
                ckpt_file = exp_dir / f"model_ckpt_steps_{ckpt_steps}.ckpt"
            else:
                ckpts = list(exp_dir.glob("model_ckpt_steps_*.ckpt"))
                if ckpts:
                    ckpts.sort(key=lambda x: int(re.search(r"_(\d+)\.ckpt", x.name).group(1)))
                    ckpt_file = ckpts[-1]

            if ckpt_file and ckpt_file.exists():
                try:
                    cpt = _safe_torch_load(ckpt_file)
                    state_dict = cpt.get("state_dict", cpt) if isinstance(cpt, dict) else {}
                    spk_weight = state_dict.get("model.spk_embed.weight", state_dict.get("spk_embed.weight"))

                    if spk_weight is not None:
                        spk_keys = hparams.get("spk_keys", [str(i) for i in range(spk_weight.shape[0])])
                        emb_dict = {
                            spk: spk_weight[i].cpu().numpy()
                            for i, spk in enumerate(spk_keys)
                            if i < spk_weight.shape[0]
                        }
                        torch.save(emb_dict, emb_path)
                        DiffSingerNotificationHub.alert(
                            f"สกัดไฟล์เสียงนักร้อง {safe_exp_stem}.emb สำเร็จ",
                            f"Successfully extracted and saved {safe_exp_stem}.emb",
                            level="success",
                            component="ONNXExporter",
                            show_toast=False,
                        )
                    else:
                        DiffSingerNotificationHub.alert(
                            "ไม่พบข้อมูล Speaker Embeddings ภายในไฟล์ Checkpoint",
                            "Could not find speaker embeddings in the checkpoint",
                            level="warning",
                            component="ONNXExporter",
                            show_toast=False,
                        )
                except Exception as e:
                    DiffSingerNotificationHub.alert(
                        f"เกิดข้อผิดพลาดขณะสร้างไฟล์ .emb: {e}",
                        "Error generating .emb",
                        level="error",
                        component="ONNXExporter",
                        exc=e,
                    )
            else:
                print("| No checkpoint found to extract .emb.", flush=True)
        else:
            print("| .emb file already exists.", flush=True)


def parse_spk_settings(export_spk, freeze_spk):
    """แยกค่าการตั้งค่า Speaker Mix สำหรับโมเดล Multi-speaker"""
    export_spk = list(export_spk) if export_spk is not None else []
    from utils.infer_utils import parse_commandline_spk_mix
    spk_name_pattern = r"[0-9A-Za-z_-]+"
    export_spk_mix = []
    for spk in export_spk:
        assert "=" in spk or "|" not in spk, \
            "You must specify an alias with 'NAME=' for each speaker mix."
        if "=" in spk:
            alias, mix = spk.split("=", maxsplit=1)
            assert re.fullmatch(spk_name_pattern, alias) is not None, f"Invalid alias '{alias}' for speaker mix."
            export_spk_mix.append((alias, parse_commandline_spk_mix(mix)))
        else:
            export_spk_mix.append((spk, {spk: 1.0}))
    freeze_spk_mix = None
    if freeze_spk is not None:
        assert "=" in freeze_spk or "|" not in freeze_spk, \
            "You must specify an alias with 'NAME=' for each speaker mix."
        if "=" in freeze_spk:
            alias, mix = freeze_spk.split("=", maxsplit=1)
            assert re.fullmatch(spk_name_pattern, alias) is not None, f"Invalid alias '{alias}' for speaker mix."
            freeze_spk_mix = (alias, parse_commandline_spk_mix(mix))
        else:
            freeze_spk_mix = (freeze_spk, {freeze_spk: 1.0})
    return export_spk_mix, freeze_spk_mix


def acoustic(
        exp: str,
        ckpt: Optional[int] = None,
        out: Optional[pathlib.Path] = None,
        freeze_gender: float = 0.0,
        freeze_velocity: bool = False,
        export_spk: Optional[List[str]] = None,
        freeze_spk: Optional[str] = None,
):
    if export_spk and freeze_spk:
        DiffSingerNotificationHub.alert(
            "ไม่สามารถใช้ --export_spk ร่วมกับ --freeze_spk พร้อมกันได้",
            "--export_spk is exclusive to --freeze_spk",
            level="error",
            component="ONNXExporter",
        )
        sys.exit(1)
    _ensure_exp_config_exists(exp)
    if out is None:
        out = root_dir / "artifacts" / exp
    export_spk_mix, freeze_spk_mix = parse_spk_settings(export_spk, freeze_spk)

    sys.argv = [sys.argv[0], "--exp_name", exp, "--infer"]
    set_hparams()
    _sync_local_hparams(exp)

    from deployment.exporters import DiffSingerAcousticExporter
    device = _resolve_export_device()
    DiffSingerNotificationHub.step(
        1, 2,
        f"กำลังส่งออกโมเดล Acoustic '{exp}' เป็นไฟล์ ONNX...",
        f"Exporting Acoustic model '{exp}' to ONNX",
        component="ONNXExporter",
    )

    try:
        exporter = DiffSingerAcousticExporter(
            device=device,
            cache_dir=root_dir / "deployment" / "cache",
            ckpt_steps=ckpt,
            freeze_gender=freeze_gender,
            freeze_velocity=freeze_velocity,
            export_spk=export_spk_mix,
            freeze_spk=freeze_spk_mix,
        )
        exporter.export(out)
        DiffSingerNotificationHub.step(
            2, 2,
            "กำลังสร้างไฟล์โครงสร้าง dsconfig.yaml และข้อมูลเสริม...",
            "Generating extra artifacts",
            component="ONNXExporter",
        )
        generate_extra_artifacts(exp, out, ckpt, model_type="acoustic")
        DiffSingerNotificationHub.alert(
            f"ส่งออกโมเดล Acoustic '{exp}' เสร็จสมบูรณ์ที่: {out}",
            f"Acoustic ONNX export completed at {out}",
            level="success",
            component="ONNXExporter",
            desktop_toast=True,
            play_sound=True,
        )
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        DiffSingerNotificationHub.alert(
            f"ส่งออกโมเดล Acoustic ล้มเหลว: {e}",
            "Export acoustic failed",
            level="error",
            component="ONNXExporter",
            exc=e,
            desktop_toast=True,
            play_sound=True,
        )
        traceback.print_exc()
        sys.exit(1)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def variance(
        exp: str,
        ckpt: Optional[int] = None,
        out: Optional[pathlib.Path] = None,
        freeze_glide: bool = False,
        freeze_expr: bool = False,
        export_spk: Optional[List[str]] = None,
        freeze_spk: Optional[str] = None,
):
    if export_spk and freeze_spk:
        DiffSingerNotificationHub.alert(
            "ไม่สามารถใช้ --export_spk ร่วมกับ --freeze_spk พร้อมกันได้",
            "--export_spk is exclusive to --freeze_spk",
            level="error",
            component="ONNXExporter",
        )
        sys.exit(1)
    _ensure_exp_config_exists(exp)
    if out is None:
        out = root_dir / "artifacts" / exp
    export_spk_mix, freeze_spk_mix = parse_spk_settings(export_spk, freeze_spk)

    sys.argv = [sys.argv[0], "--exp_name", exp, "--infer"]
    set_hparams()
    _sync_local_hparams(exp)

    from deployment.exporters import DiffSingerVarianceExporter
    device = _resolve_export_device()
    DiffSingerNotificationHub.step(
        1, 2,
        f"กำลังส่งออกโมเดล Variance '{exp}' เป็นไฟล์ ONNX...",
        f"Exporting Variance model '{exp}' to ONNX",
        component="ONNXExporter",
    )

    try:
        exporter = DiffSingerVarianceExporter(
            device=device,
            cache_dir=root_dir / "deployment" / "cache",
            ckpt_steps=ckpt,
            freeze_glide=freeze_glide,
            freeze_expr=freeze_expr,
            export_spk=export_spk_mix,
            freeze_spk=freeze_spk_mix,
        )
        exporter.export(out)
        DiffSingerNotificationHub.step(
            2, 2,
            "กำลังสร้างไฟล์ข้อมูลเสริมสำหรับ Variance...",
            "Generating extra artifacts",
            component="ONNXExporter",
        )
        generate_extra_artifacts(exp, out, ckpt, model_type="variance")
        DiffSingerNotificationHub.alert(
            f"ส่งออกโมเดล Variance '{exp}' เสร็จสมบูรณ์ที่: {out}",
            f"Variance ONNX export completed at {out}",
            level="success",
            component="ONNXExporter",
            desktop_toast=True,
            play_sound=True,
        )
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        DiffSingerNotificationHub.alert(
            f"ส่งออกโมเดล Variance ล้มเหลว: {e}",
            "Export variance failed",
            level="error",
            component="ONNXExporter",
            exc=e,
            desktop_toast=True,
            play_sound=True,
        )
        traceback.print_exc()
        sys.exit(1)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def nsf_hifigan(
        config: pathlib.Path,
        ckpt: Optional[pathlib.Path] = None,
        out: Optional[pathlib.Path] = None,
        name: str = "nsf_hifigan",
):
    if out is None:
        out = root_dir / "artifacts" / "nsf_hifigan"

    set_hparams(config.as_posix())
    model_path = pathlib.Path(hparams["vocoder_ckpt"]).resolve() if ckpt is None else ckpt

    from deployment.exporters import NSFHiFiGANExporter
    device = _resolve_export_device()
    DiffSingerNotificationHub.step(
        1, 1,
        f"กำลังส่งออก Vocoder '{name or 'nsf_hifigan'}' เป็น ONNX...",
        "Exporting NSF-HiFiGAN vocoder to ONNX",
        component="ONNXExporter",
    )

    try:
        exporter = NSFHiFiGANExporter(
            device=device,
            cache_dir=root_dir / "deployment" / "cache",
            model_path=model_path,
            model_name=name,
        )
        exporter.export(out)
        DiffSingerNotificationHub.alert(
            f"ส่งออก Vocoder ONNX เสร็จสมบูรณ์ที่: {out}",
            f"Vocoder ONNX export completed at {out}",
            level="success",
            component="ONNXExporter",
            desktop_toast=True,
            play_sound=True,
        )
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        DiffSingerNotificationHub.alert(
            f"ส่งออก Vocoder ล้มเหลว: {e}",
            "Export NSF-HiFiGAN failed",
            level="error",
            component="ONNXExporter",
            exc=e,
            desktop_toast=True,
            play_sound=True,
        )
        traceback.print_exc()
        sys.exit(1)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DiffSinger ONNX Exporter (Zero-Click CLI)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_aco = subparsers.add_parser("acoustic", help="Export DiffSinger acoustic model to ONNX format.")
    p_aco.add_argument("--exp", type=find_exp, required=True, metavar="EXP", help="Choose an experiment to export.")
    p_aco.add_argument("--ckpt", type=_non_negative_int, required=False, default=None, metavar="STEPS", help="Checkpoint training steps.")
    p_aco.add_argument("--out", type=_dir_path, required=False, default=None, help="Output directory for the artifacts.")
    p_aco.add_argument("--freeze_gender", type=_gender_float, default=0.0, help="Freeze gender value into the model.")
    p_aco.add_argument("--freeze_velocity", action="store_true", help="Freeze default velocity value into the model.")
    p_aco.add_argument("--export_spk", action="append", default=None, help="Export speaker or speaker mixture keys.")
    p_aco.add_argument("--freeze_spk", type=str, required=False, default=None, help="Freeze one speaker or speaker mixture into the model.")

    p_var = subparsers.add_parser("variance", help="Export DiffSinger variance model to ONNX format.")
    p_var.add_argument("--exp", type=find_exp, required=True, metavar="EXP", help="Choose an experiment to export.")
    p_var.add_argument("--ckpt", type=_non_negative_int, required=False, default=None, metavar="STEPS", help="Checkpoint training steps.")
    p_var.add_argument("--out", type=_dir_path, required=False, default=None, help="Output directory for the artifacts.")
    p_var.add_argument("--freeze_glide", action="store_true", help="Freeze default glide embedding into the model.")
    p_var.add_argument("--freeze_expr", action="store_true", help="Freeze default pitch expressiveness factor into the model.")
    p_var.add_argument("--export_spk", action="append", default=None, help="Export speaker or speaker mixture keys.")
    p_var.add_argument("--freeze_spk", type=str, required=False, default=None, help="Freeze one speaker or speaker mixture into the model.")

    p_voc = subparsers.add_parser("nsf_hifigan", help="Export NSF-HiFiGAN vocoder model to ONNX format.")
    p_voc.add_argument("--config", type=_existing_file_path, required=True, help="Specify a configuration file for the vocoder.")
    p_voc.add_argument("--ckpt", type=_existing_file_path, required=False, default=None, help="Specify a model path of the vocoder checkpoint.")
    p_voc.add_argument("--out", type=_dir_path, required=False, default=None, help="Output directory for the artifacts.")
    p_voc.add_argument("--name", type=str, required=False, default="nsf_hifigan", help="Specify filename (without suffix) of the target model file.")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "acoustic":
        acoustic(
            exp=args.exp,
            ckpt=args.ckpt,
            out=args.out,
            freeze_gender=args.freeze_gender,
            freeze_velocity=args.freeze_velocity,
            export_spk=args.export_spk,
            freeze_spk=args.freeze_spk,
        )
    elif args.command == "variance":
        variance(
            exp=args.exp,
            ckpt=args.ckpt,
            out=args.out,
            freeze_glide=args.freeze_glide,
            freeze_expr=args.freeze_expr,
            export_spk=args.export_spk,
            freeze_spk=args.freeze_spk,
        )
    elif args.command == "nsf_hifigan":
        nsf_hifigan(
            config=args.config,
            ckpt=args.ckpt,
            out=args.out,
            name=args.name,
        )


if __name__ == "__main__":
    main()