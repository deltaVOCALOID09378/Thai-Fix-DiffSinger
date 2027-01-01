# -*- coding: utf-8 -*-
# ==============================================================================
# File Name: test_m4_pipelines.py
# Version: 1.0
# Target Folder: tests/unit/
# Purpose: Milestone 4 unit tests for auto_pipeline, zero-sprawl config tools, space-safe inference/GUI launchers, Colab notebook, requirements.txt, and GitHub Actions CI.
# Credits: Made And Checked By DELTA SYNTH & All Agentic AI
# Original by: DELTA SYNTH
# ==============================================================================

import json
import pathlib
import re
import shlex
import subprocess
import sys
import warnings

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ═══════════════════════════════════════════════════════════════
#  1. auto_pipeline.py: needs_binarization, run_export, --no_hybrid
# ═══════════════════════════════════════════════════════════════

class TestAutoPipeline:
    def test_needs_binarization_missing_or_empty_dir(self, tmp_path):
        import auto_pipeline

        assert auto_pipeline.needs_binarization({}) is True
        assert auto_pipeline.needs_binarization({"binary_data_dir": str(tmp_path / "does_not_exist")}) is True

        empty_dir = tmp_path / "empty_bin"
        empty_dir.mkdir()
        assert auto_pipeline.needs_binarization({"binary_data_dir": str(empty_dir)}) is True

    def test_needs_binarization_partial_and_zero_byte_files(self, tmp_path):
        import auto_pipeline

        bin_dir = tmp_path / "partial_bin"
        bin_dir.mkdir()

        # Only valid split present (exact regression from crashed binarization)
        (bin_dir / "valid.data").write_bytes(b"valid-bytes")
        (bin_dir / "valid.meta").write_bytes(b"valid-meta")
        assert auto_pipeline.needs_binarization({"binary_data_dir": str(bin_dir)}) is True

        # Add 0-byte train.data and non-empty train.meta -> still incomplete!
        (bin_dir / "train.data").write_bytes(b"")
        (bin_dir / "train.meta").write_bytes(b"train-meta")
        assert auto_pipeline.needs_binarization({"binary_data_dir": str(bin_dir)}) is True

        # Populate all 4 files with non-empty bytes -> binarization complete!
        (bin_dir / "train.data").write_bytes(b"train-bytes")
        assert auto_pipeline.needs_binarization({"binary_data_dir": str(bin_dir)}) is False

    @pytest.mark.parametrize(
        "task_cls,expected_mode",
        [
            ("training.acoustic_task.AcousticTask", "acoustic"),
            ("training.variance_task.VarianceTask", "variance"),
        ],
    )
    def test_run_export_command_uses_subcommand_and_exp_flag(self, monkeypatch, task_cls, expected_mode):
        import auto_pipeline

        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(auto_pipeline.subprocess, "run", fake_run)

        ok = auto_pipeline.run_export(
            exp_name="my_singer_model",
            out_dir="/tmp/out_onnx",
            config={"task_cls": task_cls},
        )
        assert ok is True
        cmd = captured["cmd"]
        assert cmd[0] == sys.executable
        assert pathlib.Path(cmd[1]).resolve() == (REPO_ROOT / "scripts" / "export.py").resolve()
        assert cmd[2] == expected_mode
        assert "--exp" in cmd
        assert "--exp_name" not in cmd
        assert cmd[cmd.index("--exp") + 1] == "my_singer_model"
        assert cmd[cmd.index("--out") + 1] == "/tmp/out_onnx"
        assert captured["kwargs"]["cwd"] == str(REPO_ROOT)

    def test_no_hybrid_emits_capital_false_override(self):
        import auto_pipeline

        assert auto_pipeline.build_hparams_override("", no_hybrid=True) == "hybrid_cpu_gpu=False"
        assert (
            auto_pipeline.build_hparams_override("max_batch_frames=20000", no_hybrid=True)
            == "max_batch_frames=20000,hybrid_cpu_gpu=False"
        )
        assert auto_pipeline.build_hparams_override("max_batch_frames=20000", no_hybrid=False) == "max_batch_frames=20000"

    def test_load_merged_config_deep_merges_nested_dicts(self, tmp_path):
        import auto_pipeline

        base_cfg = tmp_path / "base.yaml"
        child_cfg = tmp_path / "child.yaml"
        base_cfg.write_text(
            yaml.safe_dump({"audio_sample_rate": 44100, "binarization_args": {"num_workers": 2, "shuffle": True}}),
            encoding="utf-8",
        )
        child_cfg.write_text(
            yaml.safe_dump({"base_config": [str(base_cfg)], "binarization_args": {"num_workers": 0}}),
            encoding="utf-8",
        )

        merged = auto_pipeline.load_merged_config(child_cfg)
        assert merged["audio_sample_rate"] == 44100
        assert merged["binarization_args"]["num_workers"] == 0
        assert merged["binarization_args"]["shuffle"] is True


# ═══════════════════════════════════════════════════════════════
#  2. Windows .bat Launchers: Pure ASCII, Quoted Paths, No A:\
# ═══════════════════════════════════════════════════════════════

class TestWindowsBatchLaunchers:
    @pytest.mark.parametrize("bat_name", ["run_gui.bat", "run_quickinference.bat", "run_pipeline.bat"])
    def test_bat_pure_ascii_quoted_and_no_hardcoded_developer_paths(self, bat_name):
        bat_path = REPO_ROOT / bat_name
        assert bat_path.is_file(), f"Missing launcher: {bat_name}"

        raw_bytes = bat_path.read_bytes()
        text = raw_bytes.decode("ascii")  # Raises UnicodeDecodeError if any non-ASCII byte exists

        # Must NOT contain hardcoded machine-specific drive path
        assert "A:\\RVC" not in text
        assert "A:\\" not in text

        # Must NOT invoke unquoted %conda_python% or %PYTHON_PATH%
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("::") or stripped.lower().startswith("rem "):
                continue
            assert not re.search(r'(?<!")%conda_python%(?!")', stripped), f"Unquoted %conda_python% in {bat_name}: {stripped}"
            assert not re.search(r'(?<!")%PYTHON_PATH%(?!")', stripped), f"Unquoted %PYTHON_PATH% in {bat_name}: {stripped}"

        # Must actually invoke quoted "%PYTHON_PATH%"
        assert '"%PYTHON_PATH%"' in text


# ═══════════════════════════════════════════════════════════════
#  3. GitHub Actions CI & requirements.txt
# ═══════════════════════════════════════════════════════════════

class TestCIAndRequirements:
    def test_python_app_workflow_py_compile_targets_all_exist(self):
        wf_path = REPO_ROOT / ".github" / "workflows" / "python-app.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(wf, dict)

        lint_steps = wf["jobs"]["lint-and-test"]["steps"]
        compile_step = next(s for s in lint_steps if "py_compile" in str(s.get("run", "")))
        run_cmd = compile_step["run"].replace("\\\n", " ")

        tokens = shlex.split(run_cmd)
        py_targets = [tok for tok in tokens if tok.endswith(".py")]
        assert len(py_targets) >= 15, f"Expected all core scripts in py_compile, got: {py_targets}"
        assert "scripts/pack_voicebank_dragdrop.py" not in py_targets

        missing = [t for t in py_targets if not (REPO_ROOT / t).is_file()]
        assert missing == [], f"python-app.yml py_compile references non-existent scripts: {missing}"

        # Verify flake8 excludes archive dir and config validation is recursive
        flake_step = next(s for s in lint_steps if "flake8 ." in str(s.get("run", "")))
        assert "AI_Agent_Commands_And_Archive" in flake_step["run"]

        val_steps = wf["jobs"]["validate-notebooks-and-configs"]["steps"]
        val_script = "\n".join(str(s.get("run", "")) for s in val_steps)
        assert "rglob(" in val_script

    def test_trivy_workflow_uses_verified_release_tag(self):
        wf_path = REPO_ROOT / ".github" / "workflows" / "python-package-conda.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        steps = wf["jobs"]["security-scan"]["steps"]
        trivy_uses = [s.get("uses", "") for s in steps if "trivy-action" in str(s.get("uses", ""))]
        assert trivy_uses == ["aquasecurity/trivy-action@v0.36.0"]

    def test_requirements_txt_has_no_python312_breaking_legacy_pins(self):
        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        forbidden_pins = [
            "numpy==1.23.5",
            "numba==0.56.4",
            "llvmlite==0.39.0",
            "fairseq==0.12.2",
            "librosa==0.9.1",
            "gradio==3.34.0",
            "fastapi==0.88",
            "omegaconf==2.0.6",
            "pyworld==0.3.2",
        ]
        for pin in forbidden_pins:
            assert pin not in req_text, f"Legacy Python 3.12/3.13-breaking pin still present: {pin}"
        assert "lightning>=2.5.1" in req_text
        assert "PyYAML>=" in req_text


# ═══════════════════════════════════════════════════════════════
#  4. Thai_DiffSinger_Colab_Train.ipynb Quality & Safety
# ═══════════════════════════════════════════════════════════════

class TestColabNotebook:
    def test_colab_notebook_valid_json_strict_syntax_params_and_zero_monkey_patch(self):
        nb_path = REPO_ROOT / "Thai_DiffSinger_Colab_Train.ipynb"
        assert nb_path.is_file()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat", 0) >= 4

        all_code_parts = []
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                src_lines = cell.get("source", [])
                for line in src_lines:
                    if "#@param" in line:
                        m = re.search(r"#@param\s*\{[^}]*\}(.*)$", line)
                        assert m is not None, f"Malformed #@param in cell {idx}: {line!r}"
                        assert m.group(1).strip() == "", f"Trailing text after #@param in cell {idx}: {line!r}"
                py_lines = [ln for ln in src_lines if not ln.lstrip().startswith(("!", "%"))]
                code_str = "".join(py_lines)
                compile(code_str, f"{nb_path.name}:cell_{idx}", "exec")
                all_code_parts.append(code_str)

        full_code = "\n".join(all_code_parts)
        # Must detect both MyDrive and Othercomputers
        assert "/content/drive/MyDrive" in full_code
        assert "/content/drive/Othercomputers" in full_code

        # Must NOT destructively monkey-patch repo Python source files in Drive
        assert "base_binarizer.py" not in full_code
        assert "rmvpe" not in full_code or "write_text" not in full_code
        assert "bb.write_text" not in full_code
        assert "rmvpe_inf.write_text" not in full_code
        assert "bt.write_text" not in full_code

        # Must write per-project configs under data/<singer>/config_{acoustic,variance}.yaml with separate binary dirs
        assert "config_{mode}.yaml" in full_code or "config_acoustic.yaml" in full_code
        assert "binary_acoustic" in full_code or "binary_{mode}" in full_code
        assert "binary_variance" in full_code or "binary_{mode}" in full_code

        # Must conditionally append --reset (not unconditional on resume)
        assert "existing_ckpts" in full_code
        assert "FORCE_RESET_ACOUSTIC" in full_code
        assert "FORCE_RESET_VARIANCE" in full_code


# ═══════════════════════════════════════════════════════════════
#  5. Zero Config Sprawl & Space-Safe Helpers
# ═══════════════════════════════════════════════════════════════

class TestZeroConfigSprawlAndSpaceSafety:
    def test_run_thai_finetune_writes_only_to_project_data_dir(self, tmp_path):
        import run_thai_finetune

        configs_snapshot_before = {
            p.relative_to(REPO_ROOT / "configs").as_posix(): p.read_bytes()
            for p in (REPO_ROOT / "configs").rglob("*.yaml")
        }

        info = run_thai_finetune.apply_pack_configuration(
            "2",
            project_name="My Singer 01",
            data_root=tmp_path,
        )
        aco_cfg = pathlib.Path(info["acoustic_config"])
        var_cfg = pathlib.Path(info["variance_config"])

        assert aco_cfg == tmp_path / "My_Singer_01" / "config_acoustic.yaml"
        assert var_cfg == tmp_path / "My_Singer_01" / "config_variance.yaml"
        assert aco_cfg.is_file() and var_cfg.is_file()

        aco_data = yaml.safe_load(aco_cfg.read_text(encoding="utf-8"))
        var_data = yaml.safe_load(var_cfg.read_text(encoding="utf-8"))
        assert aco_data["binary_data_dir"] == "data/My_Singer_01/binary_acoustic"
        assert var_data["binary_data_dir"] == "data/My_Singer_01/binary_variance"
        assert aco_data["binary_data_dir"] != var_data["binary_data_dir"]

        # Verify ZERO mutation inside tracked configs/
        configs_snapshot_after = {
            p.relative_to(REPO_ROOT / "configs").as_posix(): p.read_bytes()
            for p in (REPO_ROOT / "configs").rglob("*.yaml")
        }
        assert configs_snapshot_after == configs_snapshot_before

    def test_app_py_separates_binary_dirs_and_writes_zero_sprawl_configs(self, tmp_path):
        import app as web_app

        proj_dir = tmp_path / "Test_Singer"
        (proj_dir / "raw").mkdir(parents=True)
        (proj_dir / "raw" / "transcriptions.csv").write_text(
            "name,ph_seq,ph_dur\nutt01,a b,0.2 0.2\nutt02,a b,0.2 0.2\n",
            encoding="utf-8",
        )

        msg_aco, yaml_aco = web_app.generate_config(
            "Test_Singer", "Acoustic", 50000, True, "checkpoints/pretrain/aco.ckpt", data_root=tmp_path
        )
        msg_var, yaml_var = web_app.generate_config(
            "Test_Singer", "Variance", 40000, False, "", data_root=tmp_path
        )
        assert "Saved" in msg_aco and "Saved" in msg_var

        aco_parsed = yaml.safe_load(yaml_aco)
        var_parsed = yaml.safe_load(yaml_var)
        assert aco_parsed["binary_data_dir"] == "data/Test_Singer/binary_acoustic"
        assert var_parsed["binary_data_dir"] == "data/Test_Singer/binary_variance"
        assert aco_parsed["finetune_enabled"] is True
        assert aco_parsed["finetune_ckpt_path"] == "checkpoints/pretrain/aco.ckpt"
        assert var_parsed["finetune_enabled"] is False
        assert var_parsed["finetune_ckpt_path"] is None

        # Verify save_config updates the project file cleanly and rejects bad YAML
        save_ok = web_app.save_config("Test_Singer", "Acoustic", yaml_aco, data_root=tmp_path)
        assert "Saved" in save_ok
        save_err = web_app.save_config("Test_Singer", "Acoustic", "not: [valid: yaml", data_root=tmp_path)
        assert "DS-APP-YAML" in save_err

    def test_train_folder_batch_does_not_mutate_tracked_configs(self, tmp_path):
        from scripts import train_folder_batch

        src_cfg = REPO_ROOT / "configs" / "variance.yaml"
        before_bytes = src_cfg.read_bytes()

        resolved_path, exp_name, summary, changed = train_folder_batch.resolve_and_patch_config(
            src_cfg,
            output_data_root=tmp_path,
        )
        assert src_cfg.read_bytes() == before_bytes
        if changed:
            assert resolved_path.parent.parent == tmp_path
            assert resolved_path.name == "config_variance.yaml"

    def test_delta_core_detects_repo_root_and_no_destructive_patch(self):
        import delta_core

        pm = delta_core.LocalPathManager(str(REPO_ROOT))
        assert pathlib.Path(pm.diffsinger_dir).resolve() == REPO_ROOT.resolve()
        assert not (REPO_ROOT / "DiffSinger").exists()

        hw = delta_core.HardwareAccelerator()
        patched = hw.patch_diffsinger_for_universal_hardware(str(REPO_ROOT))
        assert patched == []
        assert not (REPO_ROOT / "utils" / "delta_hw_bridge.py").exists()

    def test_quickinference_space_safe_argv_and_no_conda_fallback(self, tmp_path):
        import quickinference

        py_exe = quickinference.resolve_inference_python(str(tmp_path), env_name="nonexistent_env")
        assert py_exe == sys.executable

        ds_with_spaces = str(tmp_path / "Windows 11 Pro Computer" / "My Test Song.ds")
        out_with_spaces = str(tmp_path / "Windows 11 Pro Computer" / "Render Output")
        cmd = quickinference.build_infer_command(
            "variance",
            ds_with_spaces,
            "My Singer Exp",
            out_with_spaces,
            "My Test Song_var",
            spk_name="Speaker 01",
            lang_name="th",
            predict_flags=["pitch", "energy"],
            python_exe=py_exe,
            diffsinger_dir=str(REPO_ROOT),
        )
        assert isinstance(cmd, list)
        assert cmd[0] == py_exe
        assert cmd[2] == "variance"
        assert cmd[3] == ds_with_spaces
        assert cmd[cmd.index("--exp") + 1] == "My Singer Exp"
        assert cmd[cmd.index("--spk") + 1] == "Speaker 01"
        assert cmd[cmd.index("--out") + 1] == out_with_spaces
        # No embedded literal double quotes in any argument (shell=False safe)
        for arg in cmd:
            assert not (arg.startswith('"') and arg.endswith('"')), f"Unexpected embedded quotes in argv: {arg!r}"

    def test_fix_diffsinger_pc_audit_never_mutates_configs(self, tmp_path):
        import fix_diffsinger_pc

        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        aco = cfg_dir / "acoustic_thai_finetune.yaml"
        original_content = "hnsep: vr\nval_with_vocoder: true\n"
        aco.write_text(original_content, encoding="utf-8")

        fix_diffsinger_pc.fix_yaml_configs(cfg_dir)
        assert aco.read_text(encoding="utf-8") == original_content

    def test_difftrainer_conda_wrapper_and_exp_name_resolver(self, tmp_path):
        import ast

        dt_src = (REPO_ROOT / "difftrainer.py").read_text(encoding="utf-8")
        # Ensure the buggy double-execution pattern is completely removed
        assert "&& {cmd} || {cmd}" not in dt_src
        assert '" activate ' not in dt_src or 'call "' in dt_src

        # Extract and execute the pure helper functions from difftrainer.py without needing Tkinter/CTk
        tree = ast.parse(dt_src, filename="difftrainer.py")
        helper_names = {"_conda_env_exists", "_wrap_conda_command", "_resolve_exp_name_from_dir"}
        helper_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helper_names]
        assert {n.name for n in helper_nodes} == helper_names

        ns = {"os": __import__("os")}
        exec(compile(ast.Module(body=helper_nodes, type_ignores=[]), "difftrainer.py", "exec"), ns)

        # Create fake Unix conda.sh + env dir
        conda_root = tmp_path / "miniconda"
        conda_sh = conda_root / "etc" / "profile.d" / "conda.sh"
        conda_sh.parent.mkdir(parents=True)
        conda_sh.write_text("# conda.sh\n", encoding="utf-8")
        (conda_root / "envs" / "difftrainerA").mkdir(parents=True)

        wrapped_unix = ns["_wrap_conda_command"]("python scripts/train.py", str(conda_sh), "difftrainerA", False)
        assert wrapped_unix.startswith(f'source "{conda_sh}" && conda activate difftrainerA && ')
        assert "||" not in wrapped_unix

        # Missing env falls back directly to command without double execution
        wrapped_missing = ns["_wrap_conda_command"]("python scripts/train.py", str(conda_sh), "missing_env", False)
        assert wrapped_missing == "python scripts/train.py"

        # Experiment name resolver extracts relative name inside checkpoints/
        ckpts_root = tmp_path / "checkpoints"
        exp_dir = ckpts_root / "my_singer_aco"
        exp_dir.mkdir(parents=True)
        assert ns["_resolve_exp_name_from_dir"](str(exp_dir), str(ckpts_root)) == "my_singer_aco"

