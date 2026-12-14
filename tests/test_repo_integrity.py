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
