# -*- coding: utf-8 -*-
"""
DELTA SYNTH — DiffSinger AI Training Studio v3.0.0
Safe Startup Verifier & Application Launcher (check_update.py)
ตรวจสอบความพร้อมของโฟลเดอร์และไฟล์ทั้งหมดก่อนเปิดโปรแกรม โดยไม่พังเมื่อออฟไลน์
และไม่เขียนทับไฟล์ระบบของ DELTA SYNTH โดยพลการ
"""

import os
import sys
import subprocess
try:
    import delta_core
except ImportError:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("delta_core", os.path.join(os.path.abspath(os.path.dirname(__file__)), "delta_core.py"))
    delta_core = _ilu.module_from_spec(_spec)
    sys.modules["delta_core"] = delta_core
    _spec.loader.exec_module(delta_core)
from delta_core import MAIN_PATH, APP_VERSION, LocalPathManager, HardwareAccelerator


def verify_and_launch():
    os.chdir(MAIN_PATH)
    path_mgr = LocalPathManager(MAIN_PATH)
    status = path_mgr.ensure_all_directories()
    print(f"[DELTA SYNTH v{APP_VERSION}] {status['summary_th']}")

    hw_mgr = HardwareAccelerator()
    hw_info = hw_mgr.detect_all_hardware()
    print(f"[DELTA SYNTH Hardware] {hw_mgr.format_hardware_summary_th('auto_hybrid')}")

    if os.path.exists(path_mgr.diffsinger_dir):
        patched = hw_mgr.patch_diffsinger_for_universal_hardware(path_mgr.diffsinger_dir)
        if patched:
            print(f"[DELTA SYNTH Patch] อัปเดตแพตช์ฮาร์ดแวร์อัตโนมัติ: {len(patched)} ไฟล์")

    from difftrainer import App
    app = App()
    app.mainloop()


if __name__ == "__main__":
    verify_and_launch()
