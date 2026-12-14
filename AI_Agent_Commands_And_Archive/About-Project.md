<!--
  Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
  Original by DELTA SYNTH (Patiphat Wongyai) & OpenVPI DiffSinger
  Version: 1.2 | Date: 11-12-2026
-->

# ══════════════════════════════════════
# 📋 About-Project — Thai-Fix-DiffSinger (DELTA SYNTH Edition)
# ══════════════════════════════════════

> ### ⚠️ คำสั่งบังคับ (Mandatory Directives)
> 1. **Read First:** อ่าน `AGENT.md`, `Handoff.md` และ `About-Project.md` ก่อนแก้ไขโค้ดทุกครั้ง
> 2. **Preserve Before Replace:** ห้ามลบหรือ rewrite โค้ดเดิมที่ทำงานได้อยู่แล้ว ให้แก้เฉพาะจุดที่ Root Cause
> 3. **Local Runtime Only:** ใช้ `"runtime\python.exe"` (Python 3.12.10) เสมอ ห้ามใช้ global python
> 4. **UTF-8 No BOM:** ระบุ `encoding="utf-8"` ใน File I/O ทุกครั้ง และบันทึกไฟล์เป็น UTF-8 without BOM
> 5. **Batch Standards (.bat):** ใช้ภาษาอังกฤษและ ASCII ล้วน 100% รองรับ Drag-and-Drop (`%~1`) และ loop ทำงานซ้ำ
> 6. **File Header & Versioning:** ทุกไฟล์ที่สร้างหรือแก้ต้องมี Header มาตรฐาน DELTA SYNTH และเพิ่มเลขเวอร์ชันทีละ 0.1
> 7. **100% Complete Code:** ห้ามใช้ `// ...`, `# TODO`, `pass` หรือตัดทอนโค้ด

---

## §0 — สถานะเบื้องต้น (Initial Status)

| รายการ | รายละเอียด |
|---|---|
| **ชื่อโปรเจกต์** | Thai-Fix-DiffSinger (DELTA SYNTH Edition) |
| **เวอร์ชัน** | 1.0 (Core Scripts v1.1–v2.1, Requirements v1.8) |
| **วันที่อัปเดต** | 11-12-2026 |
| **แพลตฟอร์ม** | Windows (Local PC) + Google Colab (`.ipynb`) |
| **Runtime** | `runtime\python.exe` — Python 3.12.10 |
| **สถานะ** | Active & Ready (Core scripts pass `py_compile`) |

---

## §1 — ประเภทของโปรแกรม (Program Type)

ระบบ **Singing Voice Synthesis (SVS) & Thai DiffSinger Training/Packaging Suite** ที่ต่อยอดจาก **OpenVPI DiffSinger** (44.1 kHz, Shallow Diffusion + Variance/Acoustic Models) เพื่อรองรับภาษาไทย (Thai DiffSinger AI, Thai Arpasing, Thai VCCV) และภาษาอังกฤษอย่างสมบูรณ์ พร้อม WebUI (Gradio), ระบบซ่อมแซมอัตโนมัติ (1-Click Repair), ระบบเทรน/Fine-tune และตัวแพ็กเกจคลังเสียงสำหรับ OpenUtau

---

## §2 — ที่มาและความสำคัญ (Origin)

โปรเจกต์นี้สร้างขึ้นเพื่อแก้ปัญหาการเทรนและการใช้งาน DiffSinger กับเสียงร้องภาษาไทยบน Windows และ Colab เช่น ปัญหาโฟนีมไม่ตรง, ไฟล์พจนานุกรมเสียหาย, ปัญหา PyTorch/CUDA/CPU fallback, และขั้นตอนการแพ็กเกจ Voicebank สำหรับ OpenUtau ที่ซับซ้อน

| แหล่งอ้างอิง | บทบาทในโปรเจกต์ |
|---|---|
| **OpenVPI DiffSinger** | แกนหลักของโมเดล Acoustic, Variance, Binarizer, Exporter และ Vocoder |
| **DELTA SYNTH (Patiphat Wongyai)** | ออกแบบระบบภาษาไทย, UI Bilingual (TH/EN), 1-Click Repair, Fine-tune Pipeline และ Drag-Drop Packager |
| **DiffTrainer / OpenUtau** | แนวทางสร้าง `dsdict.yaml` (`AutoDsDict.py`) และโครงสร้างคลังเสียง OpenUtau |

---

## §3 — ส่วนประกอบและภาษา (Components)

```text
Thai-Fix-DiffSinger/
├── app.py                              # Gradio WebUI (Bilingual TH/EN + VRAM Guard)
├── auto_pipeline.py                    # Safe Exec Pipeline (Config validation -> Run)
├── AutoDsDict.py                       # Automated dsdict.yaml generator (TH/EN)
├── diffsinger_enhancer.py              # Thai Phonemizer, Consonant Expansion, Vibrato/F0
├── fix_diffsinger_pc.py                # 1-Click Multi-File Repair & Dataset Validator
├── run_thai_finetune.py                # 1-Click Fine-Tuning (Binarize -> Acoustic/Variance)
├── setup_conda_envs.py / check_update.py
├── Install.bat / run_gui.bat / run_pipeline.bat / run_quickinference.bat
├── run_thai_finetune.bat / Pack_Voicebank_DragDrop.bat / Sync_Project_From_Drive.bat
├── DELTA_SYNTH_Thai_Fix_DiffSinger_Colab_v2.ipynb / Thai_DiffSinger_Colab_Train.ipynb
├── configs/                            # Kochujang_*, variance_thai_finetune.yaml, ฯลฯ
├── dictionaries/                       # พจนานุกรมโฟนีม (.txt / .yaml)
├── scripts/                            # binarize.py, train.py, export.py, vocode.py, pack_voicebank_dragdrop.py
├── modules/ / basics/ / utils/ / training/ / inference/ / preprocessing/
├── runtime/                            # Local Python 3.12.10 environment
└── Voicebanks_Ready/                   # ผลลัพธ์ Voicebank ที่แพ็กเกจพร้อมใช้
```

| ภาษา / เทคโนโลยี | หน้าที่หลัก |
|---|---|
| **Python 3.12.10** | Core DiffSinger, Gradio UI, Phonemizer, Training, Repair, ONNX Export & Packaging |
| **Windows Batch (`.bat`)** | Launcher, Drag-and-Drop Voicebank Packager, Sync & Environment Setup |
| **YAML / CSV / TXT** | Config โมเดล, `transcriptions.csv`, พจนานุกรมโฟนีม (`dsdict.yaml`) |
| **Jupyter Notebook (`.ipynb`)** | เทรนโมเดลบน Google Colab |

---

## §4 — รูปแบบการทำงาน (Workflow)

```text
[Raw Dataset + Lab/TextGrid]
        │
        ▼
[1. Repair & Validate] ──► fix_diffsinger_pc.py (ตรวจไฟล์เสีย, sync พจนานุกรม, dry-run)
        │
        ▼
[2. Dict & Enhance]    ──► AutoDsDict.py + diffsinger_enhancer.py (สร้าง dsdict.yaml, แปลงโฟนีมไทย)
        │
        ▼
[3. Binarize & Train]  ──► run_thai_finetune.py / auto_pipeline.py (Binarize -> Acoustic & Variance)
        │
        ▼
[4. Export & Package]  ──► scripts/export.py + scripts/pack_voicebank_dragdrop.py (.ckpt -> .onnx -> .zip)
        │
        ▼
[Voicebanks_Ready/ -> OpenUtau]
```

---

## §5 — แผนการทำงาน (Development Plan)

| Milestone | สถานะ | รายละเอียด |
|---|---|---|
| **M1: Core Environment & Rules** | ✅ เสร็จแล้ว | ตั้งค่า `runtime\python.exe`, `AGENT.md`, `Handoff.md`, `requirements.txt` (v1.8) |
| **M2: Thai Phonemizer & Dict** | ✅ เสร็จแล้ว | `AutoDsDict.py` (v1.1), `diffsinger_enhancer.py` (v1.1) |
| **M3: 1-Click PC Repair** | ✅ เสร็จแล้ว | `fix_diffsinger_pc.py` (v2.1) รองรับซ่อม 12 จุด + dry-run |
| **M4: WebUI & Fine-Tune** | ✅ เสร็จแล้ว | `app.py` (v1.2), `auto_pipeline.py` (v1.2), `run_thai_finetune.py` (v1.2) |
| **M5: Drag-Drop Packager** | ✅ เสร็จแล้ว | `scripts/pack_voicebank_dragdrop.py` (v1.0.0) + `Pack_Voicebank_DragDrop.bat` |
| **M6: Master Plan & Sync** | 🔄 กำลังทำ | จัดทำ `About-Project.md` และตรวจสอบความพร้อมส่งมอบ |

**Roadmap ถัดไป:**
1. ทดสอบ End-to-End Fine-Tuning ด้วย `run_thai_finetune.bat` บนชุดข้อมูลจริง
2. ทดสอบ `Pack_Voicebank_DragDrop.bat` กับทั้ง DiffSinger (`.ckpt`/`.onnx`) และ RVC (`.pth`/`.index`)
3. อัปเดต `Handoff.md` ให้สะท้อนสถานะล่าสุดของโปรเจกต์

---

## §6 — ข้อบังคับการปรับปรุง (Protocol)

ทุกการแก้ไขต้องทำตามวงจร **ANALYZE → PLAN → EXECUTE → VERIFY**:
1. **ANALYZE:** อ่านไฟล์เป้าหมายและ `AGENT.md` / `Handoff.md` ก่อนเสมอ ห้ามเดา
2. **PLAN:** ระบุไฟล์ที่กระทบ, พฤติกรรมเดิมที่ต้องรักษา และวิธีทดสอบ
3. **EXECUTE:** แก้เฉพาะจุด (Surgical Edit), คง Header + เพิ่ม Version +0.1, ใช้ `encoding="utf-8"`
4. **VERIFY:** รัน `runtime\python.exe -m py_compile` และทดสอบฟังก์ชันจริง

---

## §7 — ไฟล์วิกฤต (Critical Files)

| ไฟล์ / โฟลเดอร์ | เหตุผลที่ห้ามลบ / ต้องระวัง |
|---|---|
| `AGENT.md` / `Handoff.md` / `About-Project.md` | กฎเหล็กและสถานะงานของโปรเจกต์ |
| `runtime\python.exe` | Python interpreter หลักของทั้งโปรเจกต์ |
| `app.py` | WebUI หลัก (มี VRAM Guard และ Bilingual UI) |
| `fix_diffsinger_pc.py` | ตัวซ่อมระบบอัตโนมัติ (ห้ามทำลาย patch logic) |
| `AutoDsDict.py` & `diffsinger_enhancer.py` | แกนกลางพจนานุกรมและโฟนีมภาษาไทย |
| `scripts/binarize.py`, `export.py`, `vocode.py` | Pipeline หลักของ OpenVPI DiffSinger |
| `configs/variance_thai_finetune.yaml` | Config มาตรฐานสำหรับ Fine-tune ภาษาไทย |

---

## §8 — มาตรฐาน UI (UI Standard)

- **ภาษา:** Bilingual (Thai / English) ใน GUI และข้อความแจ้งเตือน Python (`app.py`, `auto_pipeline.py`)
- **Batch Files (`.bat`):** English + ASCII 100% เท่านั้น
- **ธีม:** DELTA SYNTH Corporate UI (`#CC2200` Red, `#1A1A1A` Black, `#F0F0F0` White, Font: Leelawadee UI)

---

## §9 — ประวัติ (Work History)

| เวอร์ชัน | วันที่ | สรุปการเปลี่ยนแปลง |
|---|---|---|
| **1.0** | 11-12-2026 | สร้าง `About-Project.md` ฉบับสมบูรณ์, ตรวจสอบโครงสร้างและ `py_compile` สคริปต์หลักทั้งหมด |
| **1.1** | 11-12-2026 | รีวิวโค้ดเชิงลึก (`/code-review`) และอัปเกรด `Thai_DiffSinger_Colab_Train.ipynb` เป็น **v4.1** (ซิงค์ขึ้น Google Drive ID `1Vwqgazukmsp52NbO_2iRE24u2VSfQ6PJ`), อัปเกรด `.github/workflows/` (`python-app.yml` v1.4 + `python-package-conda.yml` v1.3 Trivy Scan) และเพิ่มชุดเทสต์ `tests/test_repo_integrity.py` (v1.0) |
| **1.2** | 11-12-2026 | ตรวจสอบเทียบเนื้อหา รวมฟีเจอร์ที่แตกต่าง และลบไฟล์ซ้ำที่มีวงเล็บตัวเลข `(N)` ทั้งหมด 20 ไฟล์ (19 กลุ่ม) รวม `run_thai_finetune.py` (v1.4) และ `run_thai_finetune.bat` (v1.1) สำเร็จ (เหลือไฟล์ `(N)` = 0) |

---

## §10 — Verification Checklist

- [x] อ่าน `AGENT.md`, `README.md`, `Handoff.md`, `requirements.txt` ครบถ้วน
- [x] ตรวจสอบ `runtime\python.exe` (Python 3.12.10) พร้อมใช้งาน
- [x] รัน `py_compile` ผ่านทุกสคริปต์หลัก (`app.py`, `auto_pipeline.py`, `AutoDsDict.py`, `diffsinger_enhancer.py`, `fix_diffsinger_pc.py`, `run_thai_finetune.py`, `scripts/pack_voicebank_dragdrop.py`)
- [ ] ทดสอบ End-to-End Training (`run_thai_finetune.bat`) กับชุดข้อมูลจริง
- [ ] ทดสอบ `Pack_Voicebank_DragDrop.bat` กับไฟล์โมเดลจริงและเปิดใน OpenUtau
