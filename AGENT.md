<!-- ========================================== -->
<!-- File Name: AGENT.md                        -->
<!-- Version: 1.0                               -->
<!-- Target Folder: root/                       -->
<!-- Purpose: Core coding rules, architecture constraints, and execution standards for DELTA SYNTH AI agents. -->
<!-- Credits: Made And Checked By DELTA SYNTH & All Agentic AI -->
<!-- Original by: DELTA SYNTH                   -->
<!-- ========================================== -->

# AGENT RULES & CODING STANDARDS

## 1. MANDATORY PRE-WORK PROTOCOL
- **Read First:** Always read `AGENT.md`, `Handoff.md`, and other `.md` files in the workspace before generating or modifying any code.
- **Follow Handoff:** Continue work strictly from the `NEXT STEPS` section in `Handoff.md`.

## 2. FILE HEADER & VERSIONING
- Every generated or edited code file MUST start with this exact comment header:
  - `File Name`: [exact filename]
  - `Version`: [e.g., 1.0 — increment minor version like 1.1 on every edit]
  - `Target Folder`: [exact folder path, e.g., root/ or src/]
  - `Purpose`: [one-line summary of file function]
  - `Credits`: `Made And Checked By DELTA SYNTH & All Agentic AI`
  - `Original by`: `[Original Author Name or DELTA SYNTH]`

## 3. CODE QUALITY & ZERO TRUNCATION
- **100% Complete Code:** Never write `// ...`, `# TODO`, `pass`, or omit sections. Output the entire working file every time.
- **Zero Bugs:** Verify all imports, syntax, variable scopes, and error handling before responding.
- **Preserve Logic:** Do not delete existing working features unless explicitly instructed.

## 4. PYTHON & RUNTIME STANDARDS
- **UTF-8 Encoding:** Always specify `encoding="utf-8"` in all file I/O operations (`open()`, `read_text()`, `write_text()`). Save all files as UTF-8 without BOM.
- **Local Runtime:** All Python dependencies and tool packages reside in the local `runtime\` folder (`runtime\python.exe`).
- **Bilingual UI:** Display user-facing application messages and GUI labels in both Thai and English (except `.bat` files).

## 5. BATCH FILE (.bat) STANDARDS
- **English Only:** Use 100% grammatically correct English and pure ASCII characters. Zero Thai or non-ASCII text allowed.
- **Drag-and-Drop & Loop:** Support folder drag-and-drop (`%~1`), validate folder existence, and loop continuously for repeated runs.
- **Python Execution:** Always invoke `"runtime\python.exe"` by default.