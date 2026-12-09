# -*- coding: utf-8 -*-
# ==============================================================================
# File: clean_csv.py
# Path: DiffSinger\DB - Converter Portable\clean_csv.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.1
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# 1. วัน/เดือน/ปี (Date)       : 02/11/2569 (02 November 2026)
# 2. ชื่อไฟล์ที่ทำ (File Name)   : clean_csv.py
# 3. ลำดับเวอร์ชัน (Version)   : 1.5 (Bilingual & Stable CSV Sanitizer Edition)
# 4. เครดิตผู้สร้าง (Credit)    : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                              Original by Patiphat Wongyai (Delta)
# 5. ตำแหน่งที่จัดวางไฟล์ (Path) : clean_csv.py
# 6. รายละเอียดการแก้ไขงาน    : ปรับสมดุลระบบ กรองอักขระและแถวว่าง รองรับ UTF-8 Without BOM อย่างสมบูรณ์
#                              ขจัดปัญหาอักขระขยะ และแสดงการแจ้งเตือนสองภาษาตามมาตรฐานสากล

import csv
import sys
import os

# บังคับใช้ UTF-8 บน Windows Console ป้องกันปัญหาแสดงผล
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def remove_duplicate_lyrics(file_path):
    """
    ฟังก์ชันลบเนื้อร้องที่ซ้ำกันออกจากไฟล์ CSV 
    Function to remove duplicate transcriptions/lyrics from CSV while preserving UTF-8 integrity.
    """
    if not os.path.exists(file_path):
        print(f"[TH] ❌ [ERROR] ไม่พบไฟล์ (File not found): {file_path}", flush=True)
        print(f"[EN] ❌ [ERROR] File not found: {file_path}", flush=True)
        return

    seen_lyrics = set()
    cleaned_data = []

    try:
        # ใช้ 'utf-8-sig' ในการอ่านเพื่อตัด BOM ออก (หากมี) ป้องกันอักขระขยะหัวไฟล์
        with open(file_path, mode='r', encoding='utf-8-sig') as infile:
            reader = csv.DictReader(infile)
            fieldnames = reader.fieldnames
            
            target_col = None
            for col in ['text', 'ph_seq', 'lyrics']:
                if fieldnames and col in fieldnames:
                    target_col = col
                    break
            
            if not target_col:
                print(f"[TH] ⚠️ [WARNING] หาคอลัมน์เนื้อร้องไม่เจอในไฟล์ {file_path} ครับ โปรดเช็คหัวคอลัมน์อีกที", flush=True)
                print(f"[EN] ⚠️ [WARNING] Lyrics column not found in {file_path}. Please check column headers.", flush=True)
                return

            for row in reader:
                lyric = row.get(target_col, "").strip()
                if lyric and lyric not in seen_lyrics:
                    seen_lyrics.add(lyric)
                    cleaned_data.append(row)

        # เขียนข้อมูลที่ผ่านการกรองแล้วกลับลงไป ใช้ 'utf-8' ธรรมดา (Without BOM)
        with open(file_path, mode='w', encoding='utf-8', newline='') as outfile:
            writer = csv.DictWriter(outfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cleaned_data)
        
        print(f"[TH] ✅ [SUCCESS] ลบเนื้อร้องที่ซ้ำกันออกเรียบร้อย! (ตอนนี้เหลือ {len(cleaned_data)} ท่อนที่ไม่ซ้ำกัน)", flush=True)
        print(f"[EN] ✅ [SUCCESS] Duplicate lyrics removed! ({len(cleaned_data)} unique segments remaining.)", flush=True)

    except PermissionError:
        print(f"[TH] ❌ [ERROR] ไม่มีสิทธิ์เข้าถึงไฟล์ (Permission denied): {file_path}", flush=True)
        print(f"[EN] ❌ [ERROR] Permission denied: {file_path}", flush=True)
    except Exception as e:
        print(f"[TH] ❌ [ERROR] เกิดข้อผิดพลาดขณะประมวลผลไฟล์ (Error processing file): {str(e)}", flush=True)
        print(f"[EN] ❌ [ERROR] Error processing file: {str(e)}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        raw_target = sys.argv[1].strip('\"\'')
        if os.path.isfile(raw_target) and raw_target.lower().endswith(".csv"):
            csv_path = raw_target
        else:
            csv_path = os.path.join(raw_target, "transcriptions.csv")
        remove_duplicate_lyrics(csv_path)
    else:
        print("[TH] ⚠️ [WARNING] กรุณาระบุโฟลเดอร์หรือไฟล์เป้าหมายด้วยครับ (ตัวอย่าง: python clean_csv.py /path/to/folder)", flush=True)
        print("[EN] ⚠️ [WARNING] Please specify the target directory or file (e.g., python clean_csv.py /path/to/folder)", flush=True)