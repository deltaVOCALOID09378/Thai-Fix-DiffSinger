# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date        : 23/12/2569 BE (23 December 2026 CE)
# 2. File Name   : base_binarizer.py
# 3. Version     : v1.1
# 4. Target Path : DiffSinger/utils/base_binarizer.py
# 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                  Original by OpenVPI / DiffSinger & RVC Project
# 6. Purpose     : Compatibility bridge unifying BaseBinarizer & BinarizationError
#                  with basics/base_binarizer.py / โมดูลเชื่อมโยงคลาสมาตรฐาน
# ==============================================================================

"""
โมดูลเชื่อมโยงมาตรฐาน (Compatibility Bridge) สำหรับ utils/base_binarizer.py
ดึงคลาส BaseBinarizer และ BinarizationError จาก basics/base_binarizer.py มาใช้งานโดยตรง
เพื่อให้ทุกโมดูลอ้างอิงคลาสเดียวกันในหน่วยความจำ ป้องกันปัญหาคลาสซ้ำซ้อนและเวอร์ชันไม่ตรงกัน
"""

from basics.base_binarizer import BaseBinarizer, BinarizationError

__all__ = [
    "BinarizationError",
    "BaseBinarizer",
]
