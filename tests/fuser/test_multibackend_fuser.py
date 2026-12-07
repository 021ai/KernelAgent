import json
from pathlib import Path

import pytest

from zjlab_agent.fusion.runner import run_bundle_candidate, run_candidate
from zjlab_agent.fusion.stages import pipeline
from zjlab_agent.fusion.stages.compose import _load_kernels_from_summary
from zjlab_agent.fusion.stages.dispatch import _synthesize_problem_description
from zjlab_agent.fusion.stages.pipeline import run_pipeline
from zjlab_agent.backend_registry import KernelBundle, get_kernel_backend
from zjlab_agent.platform_config import get_platform


def test_backend_platform_contract():
    assert get_kernel_backend("triton").supports_platform("musa")
    assert get_kernel_backend("musa").supports_platform("musa")
    assert not get_kernel_backend("musa").supports_platform("cuda")


def test_musa_dispatch_prompt_requests_bundle():
    prompt = _synthesize_problem_description(
        {
            "id": "sg_1",
            "type": "elementwise",
            "input_shape": [8],
            "output_shape": [8],
            "ops": [{"op": "relu"}],
        },
        get_platform("musa"),
        kernel_backend="musa",
    )
    assert "binding.cpp" in prompt
    assert "kernel.mu" in prompt
    assert "MUSAExtension" in prompt
    assert "@triton.jit" not in prompt


def test_load_bundle_summary(tmp_path: Path):
    artifact_dir = tmp_path / "sg_1"
    artifact_dir.mkdir()
    files = {
        "kernel.py": "def kernel_function(x): return x\n",
        "binding.cpp": "void launch();\n",
        "kernel.mu": "__global__ void launch() {}\n",
        "setup.py": "from setuptools import setup\n",
    }
    file_paths = {}
    for name, content in files.items():
        path = artifact_dir / name
        path.write_text(content, encoding="utf-8")
        file_paths[name] = str(path)
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            [
                {
                    "id": "sg_1",
                    "success": True,
                    "kernel_backend": "musa",
                    "kernel_path": file_paths["kernel.py"],
                    "artifact_dir": str(artifact_dir),
                    "files": file_paths,
                }
            ]
        ),
        encoding="utf-8",
    )
    items = _load_kernels_from_summary(summary, expected_backend="musa")
    assert len(items) == 1
    assert set(items[0].files) == set(files)


def test_bundle_rejects_backend_mismatch(tmp_path: Path):
    summary = tmp_path / "summary.json"
    kernel = tmp_path / "kernel.py"
    kernel.write_text("def kernel_function(x): return x\n", encoding="utf-8")
    summary.write_text(
        json.dumps(
            [
                {
                    "id": "sg_1",
                    "success": True,
                    "kernel_backend": "triton",
                    "kernel_path": str(kernel),
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="backend mismatch"):
        _load_kernels_from_summary(summary, expected_backend="musa")


def test_pipeline_rejects_incompatible_backend(tmp_path: Path):
    problem = tmp_path / "problem.py"
    problem.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="does not support platform"):
        run_pipeline(
            problem_path=problem,
            extract_model="unused",
            dispatch_model="unused",
            compose_model="unused",
            dispatch_jobs=1,
            workers=1,
            max_iters=1,
            llm_timeout_s=1,
            run_timeout_s=1,
            target_platform="cuda",
            kernel_backend="musa",
        )


def test_pipeline_cli_wires_run_options_and_stage_artifacts(tmp_path, monkeypatch, capsys):
    problem = tmp_path / "level2" / "problem.py"
    problem.parent.mkdir()
    problem.touch()
    out_root = tmp_path / "reports"
    run_dir = out_root / "run"
    subgraphs = run_dir / "subgraphs.json"
    summary = run_dir / "kernels_out" / "summary.json"
    stages = []

    def extract(**options):
        stages.append("extract")
        assert options["out_root"] == out_root
        assert options["run_timeout_s"] == 90
        assert options["target_platform"] == "musa"
        run_dir.mkdir(parents=True)
        subgraphs.write_text("[{}, {}, {}]", encoding="utf-8")
        return run_dir, subgraphs

    def dispatch(**options):
        stages.append("dispatch")
        assert options["subgraphs_path"] == subgraphs
        assert options["out_dir"] == summary.parent
        assert summary.parent.is_dir()
        assert options["agent_model"] == "gpt-5"
        assert options["jobs"] == 3
        assert options["test_timeout_s"] == 7
        assert options["kernel_backend"] == "musa"
        return summary

    def compose(**options):
        stages.append("compose")
        assert options["kernels_summary_path"] == summary
        assert options["out_dir"] == run_dir / "compose_out"
        assert options["out_dir"].is_dir()
        assert options["verify"]
        return {"success": True}

    monkeypatch.setattr(pipeline, "extract_subgraphs_to_json", extract)
    monkeypatch.setattr(pipeline, "dispatch_run", dispatch)
    monkeypatch.setattr(pipeline, "compose", compose)
    assert pipeline.main([
        "--problem", str(problem), "--out-root", str(out_root),
        "--target-platform", "musa", "--kernel-backend", "musa",
        "--dispatch-jobs", "auto", "--run-timeout-s", "90",
        "--test-timeout-s", "7", "--verify",
    ]) == 0
    assert stages == ["extract", "dispatch", "compose"]
    assert json.loads(capsys.readouterr().out) == {
        "run_dir": str(run_dir),
        "subgraphs": str(subgraphs),
        "kernels_summary": str(summary),
        "composition": {"success": True},
    }


def test_bundle_file_contract():
    bundle = KernelBundle(
        {
            "kernel.py": "def kernel_function(x): return x",
            "binding.cpp": "void launch();",
            "kernel.mu": "__global__ void launch() {}",
            "setup.py": "from setuptools import setup",
        }
    )
    bundle.require(get_kernel_backend("musa"))


def test_dispatch_validates_artifacts_and_keeps_input_order(tmp_path, monkeypatch):
    from threading import Event

    from zjlab_agent.fusion.stages import dispatch

    native_files = {
        "kernel.py": "def kernel_function(x): return x\n",
        "binding.cpp": "void launch();\n",
        "kernel.mu": "__global__ void launch() {}\n",
        "setup.py": "from setuptools import setup\n",
    }
    second_finished = Event()
    completed = []

    class Agent:
        def __init__(self, **options):
            assert options["kernel_backend"] == "musa"
            assert options["target_platform"].name == "musa"

        def generate_kernel(self, problem_description, test_code):
            self.sid = next(
                line.split(": ", 1)[1]
                for line in problem_description.splitlines()
                if line.strip().startswith("Subgraph ID: ")
            )
            if self.sid == "first":
                assert second_finished.wait(timeout=5)
                return {"success": True, "kernel_code": native_files, "rounds": 1}
            if self.sid == "second":
                return {"success": True, "kernel_code": "def kernel_function(x): return x"}
            raise RuntimeError("generation failed")

        def cleanup(self):
            completed.append(self.sid)
            if self.sid == "second":
                second_finished.set()

    monkeypatch.setattr(dispatch, "KernelGenerationAgent", Agent)
    subgraphs = tmp_path / "subgraphs.json"
    subgraphs.write_text(json.dumps([
        {"id": sid, "input_shape": [8], "output_shape": [8], "ops": [{"op": "relu"}]}
        for sid in ("first", "second", "third")
    ]), encoding="utf-8")

    summary = dispatch.run(
        subgraphs, tmp_path / "kernels", jobs=2,
        target_platform="musa", kernel_backend="musa",
    )
    rows = json.loads(summary.read_text(encoding="utf-8"))
    assert [row["id"] for row in rows] == ["first", "second", "third"]
    assert completed[0] == "second"
    assert set(completed) == {"first", "second", "third"}
    assert rows[0]["success"] and set(rows[0]["files"]) == set(native_files)
    assert Path(rows[0]["kernel_path"]).read_text() == native_files["kernel.py"]
    assert not rows[1]["success"] and "invalid musa artifact" in rows[1]["message"]
    assert rows[2] == {"id": "third", "success": False, "error": "generation failed"}


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("transport", ["1", "0"])
@pytest.mark.parametrize(
    ("body", "rc", "validator"),
    [
        ("print('ALL_TESTS_PASSED')", 0, "sentinel"),
        ("print('ALL_TESTS_PASSED'); print('PASS')", 0, "run_tests"),
        ("print('PASS'); raise SystemExit(7)", 7, "unknown"),
    ],
)
def test_candidate_artifacts_and_validator(tmp_path, monkeypatch, bundle, transport, body, rc, validator):
    monkeypatch.setenv("FUSER_COMPOSE_USE_SYS_EXECUTABLE", transport)
    run_root = tmp_path / "runs"
    options = {"timeout_s": 5, "isolated": True, "deny_network": False}
    code = 'import sys\n\n' + body + "\nprint('diagnostic', file=sys.stderr)\n"
    if bundle:
        result = run_bundle_candidate({"entry.py": code}, run_root, entrypoint="entry.py", **options)
        entrypoint = "entry.py"
    else:
        source = tmp_path / "code.py"
        source.write_text(code, encoding="utf-8")
        result = run_candidate(source, run_root, **options)
        entrypoint = "candidate_main.py"

    attempt = result.stdout_path.parent
    assert (attempt / entrypoint).read_text(encoding="utf-8") == code
    assert float((attempt / "EXEC_STARTED").read_text()) == result.t_started
    assert float((attempt / "EXEC_FINISHED").read_text()) == result.t_finished
    assert (result.rc, result.passed, result.validator_used) == (rc, rc == 0, validator)
    if rc == 0:
        assert result.stderr_path.read_text(encoding="utf-8") == "diagnostic\n"
    else:
        assert result.reason == "nonzero exit code: 7"


@pytest.mark.parametrize("transport", ["1", "0"])
def test_candidate_timeout_records_terminal_marker(tmp_path, monkeypatch, transport):
    monkeypatch.setenv("FUSER_COMPOSE_USE_SYS_EXECUTABLE", transport)
    result = run_bundle_candidate(
        {"kernel.py": "import time\ntime.sleep(10)\n"}, tmp_path,
        timeout_s=0, isolated=False, deny_network=False,
    )
    assert result.rc != 0
    assert not result.passed
    finished = result.stdout_path.with_name("EXEC_FINISHED")
    assert float(finished.read_text()) == result.t_finished


def test_console_redaction_masks_active_credentials_and_legacy_labels(monkeypatch):
    from zjlab_agent.fusion.logging_utils import redact

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-secret-long")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-secret")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    assert redact("AZURE_OPENAI_API_KEY fixture-secret-long fixture-secret") == (
        "<REDACTED_KEY> <REDACTED_KEY> <REDACTED_KEY>"
    )


def test_composition_rejects_empty_retry_budget_before_work(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from zjlab_agent.fusion.stages import compose

    provider = Mock()
    monkeypatch.setattr(compose, "get_model_provider", provider)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="at least one composition attempt"):
        compose.compose(tmp_path / "problem.py", tmp_path / "subgraphs.json",
                        tmp_path / "summary.json", output, "fixture", max_iters=0)
    provider.assert_not_called()
    assert not output.exists()
