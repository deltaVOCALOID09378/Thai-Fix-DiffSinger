# ==============================================================================
# Date: 25/10/2026
# File Name: drop_spk_2.py
# Version: 1.2
# Location: Root Directory
# Credit: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#         Original by DiffSinger Project
# Description: Refactored with strict error handling and safe exit protocols.
# ==============================================================================
import argparse
import os
import pathlib
import re
import sys

root_dir = pathlib.Path(__file__).resolve().parent.parent
os.environ['PYTHONPATH'] = str(root_dir)
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import torch

from utils import safe_torch_load
from utils.bilingual_logger import log_error, log_exception, log_ok


def modify_spk_embed(spk_embed, drop=None, retain=None, fill='zeros'):
    num_spk, hidden_size = spk_embed.shape
    all_ids = set(range(num_spk))
    if drop is not None:
        drop_ids = set([int(i) for i in drop.split(',') if i != '']).intersection(all_ids)
    else:
        drop_ids = all_ids - set([int(i) for i in retain.split(',') if i != ''])

    fill_list = None
    if fill == 'zeros':
        fill_list = [0. for _ in drop_ids]
    elif fill == 'random':
        fill_list = [torch.randn(1, hidden_size, dtype=torch.float32, device='cpu') for _ in drop_ids]
    elif fill == 'mean':
        mean = torch.mean(spk_embed, dim=0, keepdim=True)
        fill_list = [mean for _ in drop_ids]
    elif fill == 'cyclic':
        retain_ids = sorted(all_ids - drop_ids)
        num_retain = len(retain_ids)
        fill_list = [spk_embed[retain_ids[i % num_retain], :] for i, _ in enumerate(drop_ids)]

    for spk_id, fill_val in zip(sorted(drop_ids), fill_list):
        spk_embed[spk_id, :] = fill_val


def main(argv=None):
    parser = argparse.ArgumentParser(description='Drop or edit spk_embed in a checkpoint.')
    parser.add_argument('input', type=str, help='Path to the input file')
    parser.add_argument('output', type=str, help='Path to the output file')
    drop_retain_group = parser.add_mutually_exclusive_group()
    drop_retain_group.add_argument('--drop', type=str, required=False, metavar='ID,ID,...',
                                   help='Drop specific speaker IDs.')
    drop_retain_group.add_argument('--retain', type=str, required=False, metavar='ID,ID,...',
                                   help='Retain specific speaker IDs and drop all the others.')
    parser.add_argument('--fill', type=str, required=False, default='zeros', metavar='METHOD',
                        choices=['zeros', 'random', 'mean', 'cyclic'],
                        help='Specify a filling method for the dropped embedding. '
                             'Available methods: zeros, random, mean, cyclic')
    parser.add_argument('--overwrite', required=False, default=False,
                        action='store_true', help='Overwrite if the output file exists.')
    args = parser.parse_args(argv)

    if args.drop is None and args.retain is None:
        log_error(
            "ต้องระบุอย่างน้อยหนึ่งตัวเลือกระหว่าง --drop หรือ --retain",
            "Either --drop or --retain must be specified.",
            code='DS-SPK-001',
            fix_th="ตัวอย่าง: python scripts/drop_spk.py in.ckpt out.ckpt --drop 0 --fill zeros",
            fix_en="Example: python scripts/drop_spk.py in.ckpt out.ckpt --drop 0 --fill zeros",
        )
        sys.exit(-1)

    if args.drop and not re.fullmatch(r'(\d+)?(,\d+)*,?', args.drop):
        log_error(
            f"รูปแบบตัวเลขของ --drop ไม่ถูกต้อง: '{args.drop}'",
            f"Invalid format for --drop: '{args.drop}'",
            code='DS-SPK-002',
            fix_th="ระบุเป็นตัวเลขคั่นด้วยจุลภาค เช่น --drop 0,1,2",
            fix_en="Pass comma-separated integer IDs, e.g. --drop 0,1,2.",
        )
        sys.exit(-1)
    if args.retain and not re.fullmatch(r'(\d+)?(,\d+)*,?', args.retain):
        log_error(
            f"รูปแบบตัวเลขของ --retain ไม่ถูกต้อง: '{args.retain}'",
            f"Invalid format for --retain: '{args.retain}'",
            code='DS-SPK-002',
            fix_th="ระบุเป็นตัวเลขคั่นด้วยจุลภาค เช่น --retain 0,1",
            fix_en="Pass comma-separated integer IDs, e.g. --retain 0,1.",
        )
        sys.exit(-1)

    try:
        input_ckpt = pathlib.Path(args.input).resolve()
        output_ckpt = pathlib.Path(args.output).resolve()

        if not input_ckpt.exists():
            log_error(
                f"ไม่พบไฟล์ checkpoint ต้นฉบับ: {input_ckpt}",
                f"The input checkpoint file does not exist: {input_ckpt}",
                code='DS-SPK-003',
                fix_th="ตรวจสอบเส้นทางไฟล์ .ckpt ต้นฉบับให้ถูกต้อง",
                fix_en="Verify the input .ckpt file path exists.",
            )
            sys.exit(-1)

        if not args.overwrite and output_ckpt.exists():
            log_error(
                f"ไฟล์ปลายทางมีอยู่แล้วหรือซ้ำกับไฟล์ต้นฉบับ: {output_ckpt}",
                f"The output file already exists or matches the input file: {output_ckpt}",
                code='DS-SPK-003',
                fix_th="หากต้องการเขียนทับไฟล์เดิมให้เพิ่มอาร์กิวเมนต์ '--overwrite'",
                fix_en="Re-run with '--overwrite' if you intend to overwrite the existing file.",
            )
            sys.exit(-1)

        ckpt_loaded = safe_torch_load(input_ckpt, map_location='cpu')
        state_dict = ckpt_loaded['state_dict']

        if 'model.fs2.spk_embed.weight' in state_dict:
            modify_spk_embed(state_dict['model.fs2.spk_embed.weight'], drop=args.drop, retain=args.retain, fill=args.fill)
        if 'model.spk_embed.weight' in state_dict:
            modify_spk_embed(state_dict['model.spk_embed.weight'], drop=args.drop, retain=args.retain, fill=args.fill)

        torch.save(ckpt_loaded, output_ckpt)
        log_ok(
            f"บันทึกไฟล์ checkpoint ที่ปรับแก้ speaker embedding เรียบร้อย: {output_ckpt}",
            f"Saved modified checkpoint with updated speaker embeddings: {output_ckpt}",
            code='DS-SPK-000',
        )

    except Exception as e:
        log_exception(
            e,
            "ไม่สามารถลบหรือแก้ไข spk_embed ใน checkpoint ได้",
            "Failed to drop/edit spk_embed in checkpoint",
            code='DS-SPK-004',
            fix_th="ตรวจสอบว่าไฟล์ checkpoint เป็น DiffSinger .ckpt ที่มี 'state_dict' ครบถ้วน",
            fix_en="Verify the checkpoint is a valid DiffSinger .ckpt containing a 'state_dict'.",
        )
        sys.exit(-1)


if __name__ == '__main__':
    main()