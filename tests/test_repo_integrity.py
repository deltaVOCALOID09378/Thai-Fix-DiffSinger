# ==============================================================================
# File Name: test_repo_integrity.py
# Version: 1.0
# Target Folder: tests/
# Purpose: Lightweight repository integrity, notebook syntax, YAML config, Batch ASCII, and Colab safety regression tests.
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import json
import pathlib
import re
import warnings

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sanitize_singer_name(name: str) -> str:
    """Mirror of Colab v4.1 Part 5.1 path-traversal sanitizer."""
    return re.sub(r'[\\/*?:"<>|\s]+', "_", (name or "").strip()).strip("._")


def _extract_latest_step(filenames):
    """Mirror of Colab v4.1 safe checkpoint step parser."""
    scored = []
    for name in filenames:
        m = re.search(r"_(\d+)\.ckpt$", name)
        if m:
            scored.append((int(m.group(1)), name))
    if not scored:
        return 0, None, 0
    scored.sort(key=lambda item: item[0])
    return scored[-1][0], scored[-1][1], len(scored)


def test_colab_notebooks_valid_json_and_python_syntax():
    notebooks = sorted(REPO_ROOT.glob("*.ipynb"))
    assert notebooks, "Expected at least one .ipynb notebook in repository root"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            assert nb.get("nbformat", 0) >= 4, f"Invalid nbformat in {nb_path.name}"
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code":
                    lines = [
                        ln for ln in cell.get("source", [])
                        if not ln.lstrip().startswith(("!", "%"))
                    ]
                    compile("".join(lines), f"{nb_path.name}:cell_{idx}", "exec")


def test_primary_colab_notebook_has_no_broken_param_comments():
    nb_path = REPO_ROOT / "Thai_DiffSinger_Colab_Train.ipynb"
    assert nb_path.is_file(), "Primary Colab notebook Thai_DiffSinger_Colab_Train.ipynb is missing"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        for line in cell.get("source", []):
            if "#@param" in line:
                # Ensure no trailing text follows the closing brace of #@param {...}
                m = re.search(r"#@param\s*\{[^}]*\}(.*)$", line)
                assert m is not None, f"Malformed #@param in cell {idx}: {line!r}"
                assert m.group(1).strip() == "", (
                    f"Trailing text after #@param breaks Colab forms in cell {idx}: {line!r}"
                )


def test_yaml_configs_and_workflows_parse_cleanly():
    yaml_files = [
        *sorted((REPO_ROOT / "configs").glob("*.yaml")),
        *sorted((REPO_ROOT / "configs").glob("*.yml")),
        *sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")),
    ]
    assert yaml_files, "Expected YAML configuration/workflow files"
    for yml_path in yaml_files:
        parsed = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"YAML root must be a mapping: {yml_path}"


def test_batch_files_are_pure_ascii():
    bat_files = sorted(REPO_ROOT.glob("*.bat"))
    assert bat_files, "Expected .bat launcher scripts in repository root"
    for bat_path in bat_files:
        raw = bat_path.read_bytes()
        try:
            raw.decode("ascii")
        except UnicodeDecodeError as exc:
            pytest.fail(f"Non-ASCII byte found in {bat_path.name} (violates AGENT.md Rule 5): {exc}")


@pytest.mark.parametrize(
    "raw_input,expected",
    [
        ("Thai_Singer_DiffSinger", "Thai_Singer_DiffSinger"),
        ("  My Singer 01  ", "My_Singer_01"),
        ("../../etc/passwd", "etc_passwd"),
        ("...", ""),
        ("", ""),
        ("a/b\\c:d*e?f", "a_b_c_d_e_f"),
    ],
)
def test_singer_name_sanitization(raw_input, expected):
    assert _sanitize_singer_name(raw_input) == expected


def test_checkpoint_step_parser_ignores_non_numeric_files():
    step, latest, count = _extract_latest_step(
        [
            "model_ckpt_steps_latest.ckpt",
            "model_ckpt_steps_20000.ckpt",
            "model_ckpt_steps_49000.ckpt",
            "model_ckpt_steps_backup.ckpt",
        ]
    )
    assert step == 49000
    assert latest == "model_ckpt_steps_49000.ckpt"
    assert count == 2


def test_all_recursive_configs_yamls_parse_cleanly():
    """Every YAML file recursively under configs/** must parse into a non-empty mapping."""
    configs_dir = REPO_ROOT / "configs"
    yaml_files = sorted(
        [*configs_dir.rglob("*.yaml"), *configs_dir.rglob("*.yml")]
    )
    assert len(yaml_files) >= 10, f"Expected recursive configs under configs/, found {len(yaml_files)}"

    rel_paths = {p.relative_to(REPO_ROOT).as_posix() for p in yaml_files}
    for required in ("configs/base.yaml", "configs/acoustic.yaml", "configs/variance.yaml"):
        assert required in rel_paths, f"Missing required Tier-1 config: {required}"

    for yml_path in yaml_files:
        parsed = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and len(parsed) > 0, (
            f"Recursive YAML config must parse to a non-empty dict: {yml_path.relative_to(REPO_ROOT)}"
        )


def test_zero_duplicate_numbered_or_gdoc_files_outside_archive():
    """No '(1)' duplicate files or '.gdoc' shortcuts may exist outside AI_Agent_Commands_And_Archive/."""
    excluded_dirs = {
        "AI_Agent_Commands_And_Archive",
        ".git",
        ".agents",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
    duplicate_re = re.compile(r"\(\d+\)")
    offenders = []

    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix.lower() == ".gdoc" or duplicate_re.search(path.name):
            offenders.append(rel)

    assert offenders == [], (
        f"Found disallowed duplicate '(N)' or '.gdoc' files outside AI_Agent_Commands_And_Archive/: {offenders}"
    )


def test_bilingual_logger_emits_structured_th_en_code_source_and_fix_hints(capsys):
    """utils/bilingual_logger.py must emit structured [TH], [EN], code, source, and fix hints in order."""
    from utils.bilingual_logger import (
        format_bilingual,
        format_bilingual_error,
        log_error,
        log_exception,
        log_warn,
    )

    msg = format_bilingual(
        "ทดสอบข้อความภาษาไทย",
        "Test English diagnostic message",
        level="ERROR",
        code="DS-TST-001",
        fix_th="แนวทางแก้ไขภาษาไทย",
        fix_en="Actionable English fix hint",
    )
    lines = msg.splitlines()
    assert len(lines) == 5, f"Expected 5 structured lines (header + TH + EN + Fix-TH + Fix-EN), got {len(lines)}: {lines}"
    assert "[❌ ERROR]" in lines[0]
    assert "[DS-TST-001]" in lines[0]
    assert "tests/test_repo_integrity.py:" in lines[0]
    assert "test_bilingual_logger_emits_structured_th_en_code_source_and_fix_hints" in lines[0]
    assert lines[1] == "  [TH] ทดสอบข้อความภาษาไทย"
    assert lines[2] == "  [EN] Test English diagnostic message"
    assert lines[3] == "  [แก้ปัญหา / Fix-TH] แนวทางแก้ไขภาษาไทย"
    assert lines[4] == "  [Action   / Fix-EN] Actionable English fix hint"

    err_msg = format_bilingual_error(
        "เกิดข้อผิดพลาด",
        "An error occurred",
        code="DS-BIN-001",
        source="basics/base_binarizer.py:410",
        fix_th="ตรวจพาธไฟล์เสียง",
        fix_en="Check audio paths",
    )
    assert err_msg.startswith("[❌ ERROR] [DS-BIN-001] [basics/base_binarizer.py:410]\n")
    assert "  [TH] เกิดข้อผิดพลาด" in err_msg
    assert "  [EN] An error occurred" in err_msg
    assert "  [แก้ปัญหา / Fix-TH] ตรวจพาธไฟล์เสียง" in err_msg
    assert "  [Action   / Fix-EN] Check audio paths" in err_msg

    # Verify stdout/stderr routing for log_warn (stdout) vs log_error/log_exception (stderr)
    log_warn("คำเตือน", "Warning", code="DS-TST-002", fix_th="แก้เตือน", fix_en="Fix warn")
    captured = capsys.readouterr()
    assert "[⚠️ WARN]" in captured.out and "[DS-TST-002]" in captured.out
    assert "[TH] คำเตือน" in captured.out and "[EN] Warning" in captured.out
    assert captured.err == ""

    log_error("ผิดพลาด", "Failure", code="DS-TST-003", fix_th="แก้พลาด", fix_en="Fix fail")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[❌ ERROR]" in captured.err and "[DS-TST-003]" in captured.err
    assert "[TH] ผิดพลาด" in captured.err and "[EN] Failure" in captured.err

    log_exception(
        RuntimeError("boom"),
        "พังระหว่างทดสอบ",
        "Failed during test",
        code="DS-TST-004",
        fix_th="ลองใหม่",
        fix_en="Retry",
        show_traceback=False,
    )
    captured = capsys.readouterr()
    assert "[DS-TST-004]" in captured.err
    assert "RuntimeError: boom" in captured.err
    assert "[TH] พังระหว่างทดสอบ (RuntimeError: boom)" in captured.err
    assert "[EN] Failed during test (RuntimeError: boom)" in captured.err

