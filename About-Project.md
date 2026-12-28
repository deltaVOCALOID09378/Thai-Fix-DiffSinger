<!--
  Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
  Original by DELTA SYNTH (Patiphat Wongyai) & OpenVPI DiffSinger
  Version: 1.4 | Date: 19-12-2026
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
| **เวอร์ชัน** | 1.3 (Unified GitHub + Drive | Core v1.1–v2.2.1 | WebUI v1.3 | Colab v4.2 | Requirements v2.0) |
| **วันที่อัปเดต** | 14-12-2026 |
| **แพลตฟอร์ม** | Windows (Local PC) + Google Colab (`.ipynb`) |
| **Runtime** | `runtime\python.exe` — Python 3.12.10 |
| **สถานะ** | Active & Unified (All Python, YAML, Batch, and Notebook checks pass) |

---

## §1 — ประเภทของโปรแกรม (Program Type)

ระบบ **Singing Voice Synthesis (SVS) & Thai DiffSinger Training/Packaging Suite** ที่ต่อยอดจาก **OpenVPI DiffSinger** (44.1 kHz, Shallow Diffusion + Variance/Acoustic Models) เพื่อรองรับ 3 ภาษา (Thai PRINTmov, English ARPAbet, Japanese Clean) อย่างสมบูรณ์ พร้อม WebUI (Gradio + WCAG AA/AAA A11y), ระบบซ่อมแซมอัตโนมัติ (1-Click Repair), ระบบเทรน/Fine-tune และตัวแพ็กเกจคลังเสียงสำหรับ OpenUtau

---

## §2 — ที่มาและความสำคัญ (Origin)

โปรเจกต์นี้สร้างขึ้นเพื่อแก้ปัญหาการเทรนและการใช้งาน DiffSinger กับเสียงร้องภาษาไทยและหลายภาษาบน Windows และ Colab เช่น ปัญหาโฟนีมไม่ตรง, ไฟล์พจนานุกรมเสียหาย, ปัญหา PyTorch/CUDA/CPU fallback, ปัญหา `pe` module & `dur_sec_to_frames`, และขั้นตอนการแพ็กเกจ Voicebank สำหรับ OpenUtau

| แหล่งอ้างอิง | บทบาทในโปรเจกต์ |
|---|---|
| **OpenVPI DiffSinger** | แกนหลักของโมเดล Acoustic, Variance, Binarizer, Exporter และ Vocoder |
| **DELTA SYNTH (Patiphat Wongyai)** | ออกแบบระบบ 3 ภาษา (TH/EN/JA), UI Bilingual + A11y, 1-Click Repair, Fine-tune Pipeline, Colab v4.2 และ Drag-Drop Packager |
| **DiffTrainer / OpenUtau** | แนวทางสร้าง `dsdict.yaml` (`AutoDsDict.py`) และโครงสร้างคลังเสียง OpenUtau |

---

## §3 — ส่วนประกอบและภาษา (Components)

```text
Thai-Fix-DiffSinger/
├── app.py                              # Gradio WebUI v1.3 (Bilingual TH/EN + VRAM Guard + WCAG A11y)
├── auto_pipeline.py                    # Safe Exec Pipeline v1.3 (Config validation -> Run)
├── AutoDsDict.py                       # Automated dsdict.yaml generator (TH/EN)
├── diffsinger_enhancer.py              # Thai Phonemizer, Consonant Expansion, Vibrato/F0
├── fix_diffsinger_pc.py                # 1-Click Multi-File Repair & Dataset Validator
├── run_thai_finetune.py                # 1-Click Fine-Tuning v1.4 (Binarize -> Acoustic/Variance)
├── export_onnx.py / export_ckpt_to_onnx_menu.py / pack_openutau_voicebank.py
├── Install.bat / run_gui.bat / run_pipeline.bat / run_quickinference.bat
├── run_thai_finetune.bat / Pack_Voicebank_DragDrop.bat / sync_pc_from_drive.bat
├── Thai_DiffSinger_Colab_Train.ipynb   # Unified Colab Pipeline v4.2
├── configs/                            # variance_thai_finetune.yaml, acoustic_thai_finetune.yaml, etc.
├── dictionaries/                       # thai_dict.txt, arpasing_dict.txt, japanese_dict.txt, langloader.yaml, merge_list.yaml
├── scripts/                            # binarize.py (v1.7), train.py, export.py (v2.2.1), vocode.py
├── preprocessing/                      # variance_binarizer.py (v2.2 with _infer_utterance_lang)
├── training/                           # variance_task.py (v1.7)
├── modules/pe/__init__.py              # Pitch Extractor init (initialize_pe)
├── utils/                              # phoneme_utils.py (v2.1), binarizer_utils.py (v2.0), base_binarizer.py (v1.0.1)
├── tests/test_repo_integrity.py        # Repository integrity & Colab helper tests (v1.0)
├── runtime/                            # Local Python 3.12.10 environment
└── Voicebanks_Ready/                   # ผลลัพธ์ Voicebank ที่แพ็กเกจพร้อมใช้
```

| ภาษา / เทคโนโลยี | หน้าที่หลัก |
|---|---|
| **Python 3.12.10** | Core DiffSinger, Gradio UI, Phonemizer, Training, Repair, ONNX Export & Packaging |
| **Windows Batch (`.bat`)** | Launcher, Drag-and-Drop Voicebank Packager, Sync & Environment Setup (Pure ASCII) |
| **YAML / CSV / TXT** | Config โมเดล, `transcriptions.csv`, พจนานุกรมโฟนีม (`dsdict.yaml`) |
| **Jupyter Notebook (`.ipynb`)** | เทรนโมเดลบน Google Colab (v4.2) |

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
[3. Binarize & Train]  ──► run_thai_finetune.py / Thai_DiffSinger_Colab_Train.ipynb v4.2 (Binarize -> Acoustic & Variance)
        │
        ▼
[4. Export & Package]  ──► scripts/export.py (v2.2.1) + pack_openutau_voicebank.py (.ckpt -> .onnx -> .zip)
        │
        ▼
[Voicebanks_Ready/ -> OpenUtau]
```

---

## §5 — แผนการทำงาน (Development Plan)

| Milestone | สถานะ | รายละเอียด |
|---|---|---|
| **M1: Core Environment & Rules** | ✅ เสร็จแล้ว | ตั้งค่า `runtime\python.exe`, `AGENT.md`, `Handoff.md`, `requirements.txt` (v2.0) |
| **M2: Thai Phonemizer & Dict** | ✅ เสร็จแล้ว | `utils/phoneme_utils.py` (v2.1), `AutoDsDict.py` (v1.1), `diffsinger_enhancer.py` (v1.1) |
| **M3: 1-Click PC Repair** | ✅ เสร็จแล้ว | `fix_diffsinger_pc.py` (v2.1) รองรับซ่อม 12 จุด + dry-run |
| **M4: WebUI & Fine-Tune** | ✅ เสร็จแล้ว | `app.py` (v1.3 A11y), `auto_pipeline.py` (v1.3), `run_thai_finetune.py` (v1.4) |
| **M5: Drag-Drop Packager & Export** | ✅ เสร็จแล้ว | `scripts/export.py` (v2.2.1), `export_onnx.py` (v2.0), `pack_openutau_voicebank.py` (v1.0) |
| **M6: Master Plan & GitHub+Drive Unification** | ✅ เสร็จแล้ว | รวมโค้ด Google Drive + GitHub เป็นหนึ่งเดียว, ลบไฟล์ซ้ำ `(N)` ทั้งหมด, อัปเกรด Colab v4.2 |

**Roadmap ถัดไป:**
1. Push unified bundle (`Thai_Fix_DiffSinger_Unified.bundle`) ขึ้น GitHub ด้วย `Push_Unified_To_GitHub.bat`
2. ทดสอบ End-to-End Training บน Google Colab ด้วย `Thai_DiffSinger_Colab_Train.ipynb` (v4.2)
3. ทดสอบ `Pack_Voicebank_DragDrop.bat` กับไฟล์โมเดลจริงและเปิดใน OpenUtau

---

## §6 — ข้อบังคับการปรับปรุง (Protocol)

ทุกการแก้ไขต้องทำตามวงจร **ANALYZE → PLAN → EXECUTE → VERIFY**:
1. **ANALYZE:** อ่านไฟล์เป้าหมายและ `AGENT.md` / `Handoff.md` ก่อนเสมอ ห้ามเดา
2. **PLAN:** ระบุไฟล์ที่กระทบ, พฤติกรรมเดิมที่ต้องรักษา และวิธีทดสอบ
3. **EXECUTE:** แก้เฉพาะจุด (Surgical Edit), คง Header + เพิ่ม Version +0.1, ใช้ `encoding="utf-8"`
4. **VERIFY:** รัน `py_compile`, `yaml.safe_load`, `tests/test_repo_integrity.py` และทดสอบฟังก์ชันจริง

---

## §7 — ไฟล์วิกฤต (Critical Files)

| ไฟล์ / โฟลเดอร์ | เหตุผลที่ห้ามลบ / ต้องระวัง |
|---|---|
| `AGENT.md` / `Handoff.md` / `About-Project.md` | กฎเหล็กและสถานะงานของโปรเจกต์ |
| `runtime\python.exe` | Python interpreter หลักของทั้งโปรเจกต์ |
| `app.py` | WebUI หลัก v1.3 (มี VRAM Guard, Bilingual UI และ WCAG A11y) |
| `utils/phoneme_utils.py` & `preprocessing/variance_binarizer.py` | แกนกลางโฟนีม 3 ภาษา (TH/EN/JA) และการ infer ภาษาของ utterance |
| `modules/pe/__init__.py` & `utils/binarizer_utils.py` | Pitch extractor init (`initialize_pe`) และ `dur_sec_to_frames` |
| `scripts/binarize.py`, `scripts/export.py`, `training/variance_task.py` | Pipeline หลักของ DiffSinger |
| `configs/variance_thai_finetune.yaml` | Config มาตรฐานสำหรับ Fine-tune 3 ภาษา |

---

## §8 — มาตรฐาน UI (UI Standard)

- **ภาษา:** Bilingual (Thai / English) ใน GUI และข้อความแจ้งเตือน Python (`app.py`, `auto_pipeline.py`)
- **Batch Files (`.bat`):** English + ASCII 100% เท่านั้น
- **ธีม & Accessibility (WCAG AA/AAA):** DELTA SYNTH Corporate UI (`#CC2200` Red, `#FF8844` Focus Ring 3px, `#1A1A1A` Black, `#F0F0F0` / `#D4D4E0` High-Contrast Text, Minimum 48x48px Tap Targets, `prefers-reduced-motion: reduce`, Semantic `<header role="banner">`)

---

## §9 — ประวัติ (Work History)

| เวอร์ชัน | วันที่ | สรุปการเปลี่ยนแปลง |
|---|---|---|
| **1.0** | 11-12-2026 | สร้าง `About-Project.md` ฉบับสมบูรณ์, ตรวจสอบโครงสร้างและ `py_compile` สคริปต์หลักทั้งหมด |
| **1.1** | 11-12-2026 | รีวิวโค้ดเชิงลึก (`/code-review`) และอัปเกรด `Thai_DiffSinger_Colab_Train.ipynb` เป็น **v4.1**, `.github/workflows/` (`python-app.yml` v1.4 + `python-package-conda.yml` v1.3) และ `tests/test_repo_integrity.py` (v1.0) |
| **1.2** | 11-12-2026 | ตรวจสอบเทียบเนื้อหา รวมฟีเจอร์ที่แตกต่าง และลบไฟล์ซ้ำที่มีวงเล็บตัวเลข `(N)` ทั้งหมด |
| **1.3** | 14-12-2026 | รวมโค้ด Google Drive (`Thai-Fix-DiffSinger`) กับ GitHub เป็นชุดเดียวกัน, อัปเกรด `app.py` เป็น **v1.3** (WCAG AA/AAA A11y), อัปเกรด `Thai_DiffSinger_Colab_Train.ipynb` เป็น **v4.2** (รวม Drive v4.1 + v4.0 Cell 1.3 auto-patches), ซิงค์ไฟล์ล่าสุดทั้งหมดขึ้น Google Drive และจัดทำ Git bundle สำหรับ push ขึ้น GitHub |
| **1.4** | 19-12-2026 | ทำความสะอาด `DiffSinger/` ด้วย `/agent-workspace-archive` ย้ายไฟล์ที่ไม่ใช่โค้ดตัวหลัก 9 รายการเข้า `AI_Agent_Commands_And_Archive/` (`Command_Runners/` 7 ไฟล์, `Unused_Files/` 2 ไฟล์), อัปเดตดัชนี `AI_Agent_Commands_And_Archive/README.md` (v1.1), บันทึกรายชื่อไฟล์ทั้งหมดลง `DiffSinger/.gitignore` (UTF-8 without BOM), ยืนยันด้วย `git check-ignore -v` และตรวจ syntax `Thai_DiffSinger_Colab_Train.ipynb` ผ่าน |

---

## §10 — Verification Checklist

- [x] อ่าน `AGENT.md`, `README.md`, `Handoff.md`, `requirements.txt` ครบถ้วน
- [x] ตรวจสอบ `py_compile` ผ่านทุกสคริปต์ Python ในโปรเจกต์
- [x] ตรวจสอบ `yaml.safe_load` ผ่านทุกไฟล์ `.yml` / `.yaml`
- [x] ตรวจสอบ `.bat` ทุกไฟล์เป็น 100% Pure ASCII และไม่พบไฟล์ซ้ำ `(N)` ในโปรเจกต์
- [x] ตรวจสอบ `tests/test_repo_integrity.py` และ Zero-Data-Exposure ผ่านทั้งหมด
- [ ] ทดสอบ End-to-End Training (`run_thai_finetune.bat` / Colab v4.2) กับชุดข้อมูลจริง
- [ ] ทดสอบ `Pack_Voicebank_DragDrop.bat` กับไฟล์โมเดลจริงและเปิดใน OpenUtau
