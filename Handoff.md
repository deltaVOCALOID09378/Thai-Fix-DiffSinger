<!-- ========================================== -->
<!-- File Name: Handoff.md                      -->
<!-- Version: 1.5                               -->
<!-- Target Folder: root/                       -->
<!-- Purpose: Session state tracker and task handover log for seamless AI agent continuity. -->
<!-- Credits: Made And Checked By DELTA SYNTH & All Agentic AI -->
<!-- Original by: DELTA SYNTH                   -->
<!-- ========================================== -->

# PROJECT HANDOFF LOG

## 1. PROJECT OVERVIEW
- **Project Name:** Thai-Fix-DiffSinger (DELTA SYNTH Edition)
- **Developer:** DELTA SYNTH
- **Current Build Version:** 1.4 (Unified GitHub + Drive | Colab v4.2 | WebUI A11y v1.3 | CI/CD v1.4)
- **Environment:** Windows | Local Python (`runtime\python.exe` 3.12.10) | Google Colab | UTF-8 without BOM

## 2. COMPLETED TASKS
- [x] Initialized project folder structure and local `runtime\` environment.
- [x] Created `AGENT.md`, `Handoff.md`, and `About-Project.md` documentation rules.
- [x] Completed 5-Pillar Adversarial Code Review (`/code-review`) on `Thai_DiffSinger_Colab_Train 4.0.ipynb` and `.github/workflows/`.
- [x] Upgraded Colab notebook to **v4.2**: merged Drive v4.1 (GPU auto-tuning, Local SSD binary caching, zombie subprocess cleanup on `KeyboardInterrupt`, `SINGER_NAME` path-traversal sanitization, atomic ZIP write, fixed `#@param` widgets) with v4.0 Cell 1.3 auto-patches (`modules/pe/__init__.py` `initialize_pe()` & `utils/binarizer_utils.py` `dur_sec_to_frames()`).
- [x] Upgraded `app.py` to **v1.3** (WCAG AA/AAA A11y): `:focus-visible` 3px `#FF8844` ring, 48x48px minimum tap targets, `@media (prefers-reduced-motion: reduce)`, `#D4D4E0` header contrast, and `<header class="app-header" role="banner" aria-label="DELTA SYNTH DiffSinger Studio Header">`.
- [x] Unified Google Drive (`Thai-Fix-DiffSinger`) and GitHub (`deltaVOCALOID09378/Thai-Fix-Diffsinger`) into 1 canonical codebase:
  - Deduplicated all 15 `(N)` numbered duplicate files in `repo/` (renamed 7 canonicals, removed 8 redundant copies).
  - Synced all latest verified modules: `utils/phoneme_utils.py` (v2.1), `utils/binarizer_utils.py` (v2.0), `utils/base_binarizer.py` (v1.0.1), `modules/pe/__init__.py`, `preprocessing/variance_binarizer.py` (v2.2 with `_infer_utterance_lang()`), `training/variance_task.py` (v1.7), `scripts/binarize.py` (v1.7), `scripts/export.py` (v2.2.1), `configs/variance_thai_finetune.yaml`, `requirements.txt` (v2.0), `export_onnx.py` (v2.0), `export_ckpt_to_onnx_menu.py` (v1.5.0), `pack_openutau_voicebank.py` (v1.0), `run_thai_finetune.py` (v1.4), `run_thai_finetune.bat`, `auto_pipeline.py` (v1.3), `tests/test_repo_integrity.py` (v1.0), `.github/workflows/{python-app.yml,python-package-conda.yml}`.
- [x] Synced updated files back to Google Drive and archived superseded duplicates into `AI_Agent_Commands_And_Archive`.
- [x] Executed `/agent-workspace-archive` & `/save_and_summarize` on `DiffSinger/` (2026-12-19):
  - Archived 9 non-core root items into `AI_Agent_Commands_And_Archive/` (`Command_Runners/`: `0.4.36`, `0.7.0`, `1.10.0`, `Push_Unified_To_GitHub.bat`, `Thai_Fix_DiffSinger_Unified.bundle`, `sync_pc_from_drive.bat`, `Sync_Project_From_Drive.bat`; `Unused_Files/`: `CREDITS_PHONEMES.md.gdoc`, `Thai_DiffSinger_Colab_Train_4_0.ipynb`).
  - Updated `AI_Agent_Commands_And_Archive/README.md` (v1.1) with full index metadata and sizes.
  - Updated `DiffSinger/.gitignore` to ignore `AI_Agent_Commands_And_Archive/` and record every processed filename (verified via `git check-ignore -v`).
  - Preserved all active entry points, `TH-th.yaml`, `check_update.py`, `ds_notifier.py`, `diffsinger_studio.py`, `Thai_DiffSinger_Colab_Train.ipynb`, `Logs/`, and user data directories.
- [x] Packaged portable Git bundle (`Thai_Fix_DiffSinger_Unified.bundle`) + 1-click Windows `Push_Unified_To_GitHub.bat` for pushing unified commits to GitHub (now archived together in `AI_Agent_Commands_And_Archive/Command_Runners/`).

## 3. CURRENT STATUS & KNOWN ISSUES
- **Working:** All Python files pass `py_compile`, all YAML files pass `yaml.safe_load`, all `.bat` files are 100% pure ASCII, all `.ipynb` files are valid JSON + Python AST, and zero `(N)` duplicate files remain.
- **Active Notes:** GitHub push requires user credentials on local Windows (`Push_Unified_To_GitHub.bat` or `git pull` from bundle). Local `runtime\python.exe` runs `tests/test_repo_integrity.py` assertions directly; GitHub Actions runs `pytest` automatically.

## 4. NEXT STEPS (ACTION REQUIRED)
1. Run `Push_Unified_To_GitHub.bat` on local Windows (or `git pull Thai_Fix_DiffSinger_Unified.bundle main && git push origin main`) to push the unified commit to GitHub.
2. Run an end-to-end training & export smoke test on Google Colab using `Thai_DiffSinger_Colab_Train.ipynb` (v4.2).
3. Test `Pack_Voicebank_DragDrop.bat` with exported ONNX models in OpenUtau.

## 5. KEY FILE MAP
- `AGENT.md` — Core coding rules and strict constraints.
- `About-Project.md` — Master project architecture & work history (v1.3).
- `Handoff.md` — Current progress and next task instructions (v1.4).
- `Thai_DiffSinger_Colab_Train.ipynb` — Unified Colab Pipeline v4.2.
- `app.py` — Gradio WebUI v1.4 (Bilingual + VRAM Guard + WCAG A11y, queue enabled, port 20320).
- `.github/workflows/python-app.yml` — Cross-platform Python Lint, Syntax, Notebook, YAML & Batch ASCII CI (v1.4).
- `.github/workflows/python-package-conda.yml` — Trivy Security & Secret Scanning CI (v1.3).
- `tests/test_repo_integrity.py` — Repository integrity & Colab helper regression tests (v1.0).
- `runtime\python.exe` — Local Python 3.12.10 interpreter for all scripts.

## SESSION UPDATE — 24-12-2026 เวลา 00:29 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขบั๊กวิกฤต `ValueError: Need to enable queue to use generators.` ใน `app.py` (v1.3 → v1.4): เพิ่ม `app.queue()` ก่อน `app.launch()` เปลี่ยน `server_port` 7860 → 20320 ตามเอกสาร ลบ `scale` kwarg unused 6 จุด แก้ UserWarning unused kwarg
- **สถานะระบบ:** พร้อมใช้งาน (ผ่าน `ast.parse`, `py_compile` ผ่าน `runtime\python.exe`)
- **งานค้าง:** ทดสอบ WebUI จริงบนเบราว์เซอร์ (http://127.0.0.1:20320) เพื่อยืนยันว่าไม่มี ValueError เมื่อใช้งาน generator functions
- **บันทึกอ้างอิง:** history/24-12-2026_00-29.น.md (โฟลเดอร์ history ของโปรเจกต์หลัก)

## SESSION UPDATE — 25-12-2026 (Kochujang Voicebank Packaging & QA Fix)
- **งานที่เสร็จในรอบนี้:**
  - ตรวจสอบคลังเสียง Kochujang ทั้งหมดใน `DiffSinger/checkpoints/Kochujang Full/` และ `DiffSinger/Voicebanks_Ready/Kochujang_Full/`
  - พบและแก้บั๊กสำคัญในแพ็กเกจรอบก่อน (`Kochujang_OpenUtau_3Lang.zip`) และ `pack_openutau_voicebank.py`:
    1. **ขาด `phonemes.json` และ `dsconfig.yaml` ชี้ `phonemes: dictionary.txt` ผิดประเภท** (G2P word dict 172 รายการ แทนที่จะเป็น phoneme-ID map `1..120` ตรงกับ `fs2.txt_embed.weight` shape `(121, 384)` ของ `acoustic.onnx`) → สร้าง `phonemes.json` (130 entries, vocab_size=121) จาก `checkpoints/Kochujang Full/acoustic/config.yaml` + `dictionary-{th,en,ja}.txt`
    2. **`dsconfig.yaml` ใช้คีย์และค่าที่ผิด**: แก้ `use_shallow_diffusion: true` → `use_variable_depth: true`, `max_depth: 0.4` → `max_depth: 0.6` (`1 - T_start`), เพิ่ม `mel_scale: slaney`, และแก้ `vocoder: nsf_hifigan.onnx` → `vocoder: pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` ตาม `acoustic_exporter.py` และ `acoustic/config.yaml`
    3. **แก้ `pack_openutau_voicebank.py`**: เพิ่มการคัดลอก `phonemes.json`, `*.phonemes.json`, `*.languages.json` และไม่ให้เขียนทับ `phonemes:` (ที่เป็นไฟล์ `.json`) หรือ `vocoder:` (เมื่อไม่มีไฟล์ vocoder แนบมา)
  - ประกอบและแพ็กคลังเสียงใหม่แบบ 3 ภาษา (TH/EN/JA, Acoustic-only ready) ที่:
    - โฟลเดอร์: `DiffSinger/artifacts/openutau_voicebanks/Kochujang/` (13 ไฟล์ รวม `phonemes.json`)
    - ไฟล์ติดตั้ง: `DiffSinger/artifacts/openutau_voicebanks/Kochujang_OpenUtau_3Lang.zip`
  - รันการตรวจสอบ `tests/test_repo_integrity.py` ผ่าน stub `pytest` บน `runtime\python.exe` (3.10.11): **11 passed, 0 failed**
  - ตรวจสอบ `Thai_DiffSinger_Colab_Train.ipynb`: ไม่พบ git conflict marker (`<<<<<<<`/`>>>>>>>`/`=======` = 0 จุด)
- **Root Cause ของ `variance-model-80000-step.ckpt` (ยืนยันเชิงคณิตศาสตร์แล้ว):**
  - `acoustic/config.yaml` merge 3-way (`a/th/a/en/aa` ฯลฯ) → `vocab_size = 121` (ตรงกับ `acoustic.ckpt` และ `acoustic.onnx`)
  - `variance/config.yaml` merge 2-way (`th/a/en/aa` ฯลฯ) → `vocab_size = 126`
  - `variance-model-80000-step.ckpt` มี `fs2.txt_embed.weight = (131, 384)` → ถูกเทรนด้วย **`merged_phoneme_groups: []`** (ไม่ merge เลย) ทำให้ `vocab_size = 131` ตรงเป๊ะ
- **งานค้าง:** ทดสอบติดตั้ง `Kochujang_OpenUtau_3Lang.zip` ใน OpenUtau จริง (`Tools -> Install Singers...`) กับ Vocoder `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`, และพิจารณาคืนพื้นที่ไดรฟ์ E: (ว่าง ~0.63 GB) หลังยืนยันว่าแพ็กเกจใหม่ใช้งานได้จริง (ลบ `Voicebanks_Ready/Kochujang_Full_OpenUtau_Voicebank.zip` 869 MB + `_raw_checkpoints/` 699 MB)