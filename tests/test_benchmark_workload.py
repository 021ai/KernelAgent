import sys
from logging import getLogger

import pytest
import torch

from zjlab_agent.optimization.components.benchmarking.device_events import measure_event_windows
from zjlab_agent.optimization.components.benchmarking.workload import (
    CompilationError,
    import_module,
    prepare_pytorch_model,
)


def test_cuda_measurement_adapter_passes_options_and_stages_sources(tmp_path, monkeypatch):
    from zjlab_agent.optimization.components.benchmarking import benchmark
    from zjlab_agent.platform.nvidia import NvidiaBenchmarker

    calls = []
    logger = getLogger(__name__)
    lock = object()
    problem = tmp_path / "problem.py"

    class Engine:
        def __init__(self, logger, artifacts_dir, benchmark_lock, **options):
            calls.append((logger, artifacts_dir, benchmark_lock, options))

        def benchmark_kernel(self, candidate, source):
            assert candidate == tmp_path / "artifacts" / "initial_kernel.py"
            assert candidate.read_text() == "initial"
            assert source == problem
            return {"time_ms": 2.0, "samples_ms": [1.0, 2.0, 3.0]}

        def benchmark_pair(self, parent, candidate, source):
            assert parent.relative_to(tmp_path).as_posix() == "paired_artifacts/parent/kernel.py"
            assert candidate.relative_to(tmp_path).as_posix() == "paired_artifacts/candidate/kernel.py"
            assert [parent.read_text(), candidate.read_text()] == ["before", "after"]
            assert source == problem
            return {"time_ms": 2.0}, {"time_ms": 1.0, "case_measurements": ["coverage"]}

    monkeypatch.setattr(benchmark, "Benchmark", Engine)
    adapter = NvidiaBenchmarker(tmp_path, logger, lock, 4, 8)
    assert adapter.benchmark_kernel_samples("initial", problem) == [1.0, 2.0, 3.0]
    before, after = adapter.benchmark_pair("before", "after", problem)
    assert (before["time_ms"], after["time_ms"]) == (2.0, 1.0)
    assert adapter.last_case_measurements == ["coverage"]
    assert calls == [(logger, tmp_path / "artifacts", lock, {
        "worker_id": -1, "warmup": 4, "repeat": 8,
    })] * 2


def test_event_windows_measure_after_warmup_and_average_each_batch():
    steps = []

    class DeviceEvents:
        def synchronize(self):
            steps.append("sync")

        def Event(self, *, enable_timing):
            assert enable_timing
            steps.append("event")
            return self

        def record(self):
            steps.append("record")

        def elapsed_time(self, end):
            steps.append("elapsed")
            return 6.0

    def invoke():
        steps.append("call")

    assert measure_event_windows(invoke, DeviceEvents(), warmup=2, repeat=3, windows=2) == [2.0, 2.0]
    window = ["event", "event", "record", "call", "call", "call", "record", "sync", "elapsed"]
    assert steps == ["call", "call", "sync"] + window * 2


def test_failed_workload_import_preserves_previously_loaded_module(tmp_path, monkeypatch):
    valid = tmp_path / "valid.py"
    invalid = tmp_path / "invalid.py"
    valid.write_text("TOKEN = 5\n")
    invalid.write_text("raise RuntimeError('bad workload')\n")
    name = "isolated_benchmark_workload"
    monkeypatch.delitem(sys.modules, name, raising=False)
    previous = import_module(valid, name)
    try:
        with pytest.raises(CompilationError, match="bad workload"):
            import_module(invalid, name)
        assert sys.modules[name] is previous
    finally:
        sys.modules.pop(name, None)


def test_reference_loading_uses_requested_device_and_preserves_loss_dtypes(tmp_path):
    path = tmp_path / "problem.py"
    path.write_text(
        "import torch\nModel = torch.nn.CrossEntropyLoss\n"
        "def get_inputs():\n"
        "    return torch.ones(2, 3, dtype=torch.float64), torch.zeros(2, dtype=torch.long)\n"
    )
    model, (logits, labels) = prepare_pytorch_model(path, device="cpu")
    assert logits.device.type == labels.device.type == "cpu"
    assert logits.dtype == torch.float32 and labels.dtype == torch.long
    assert model(logits, labels).isfinite()


def test_subprocess_preserves_preview_failure_payload(tmp_path, monkeypatch, capsys):
    from zjlab_agent.optimization.components.benchmarking import kernel_subprocess

    problem = tmp_path / "problem.py"
    problem.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x): return x\n"
        "def get_inputs(): return [torch.ones(2)]\n"
    )
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "import torch\n"
        "def kernel_function(x):\n"
        "    assert torch.is_inference_mode_enabled()\n"
        "    raise RuntimeError('bad candidate')\n"
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--problem", str(problem), "--kernel", str(candidate),
        "--device", "cpu", "--quiet", "--json", str(output),
    ])

    with pytest.raises(SystemExit) as stopped:
        kernel_subprocess.main()

    import json

    assert stopped.value.code == 1
    assert json.loads(output.read_text())["kernels"]["candidate"] == {
        "time_ms": float("inf"), "error": "candidate failed to execute: bad candidate",
    }
    assert "candidate failed: candidate failed to execute: bad candidate" in capsys.readouterr().out


def test_example_check_stages_a_standalone_test_runtime(tmp_path):
    import os
    import subprocess

    from zjlab_agent.verification.workspace import write_tests

    script, = write_tests(tmp_path, ["""
import torch
from kernel_example_check import verify_example

class Reference(torch.nn.Module):
    def forward(self, x):
        return x.relu()

def candidate(x):
    return x.relu()

assert verify_example.__module__ == "kernel_example_check"
inputs = lambda: [torch.tensor([-1.0, 0.0, 2.0])]
assert verify_example(Reference, inputs, list, candidate, device="cpu")
assert not verify_example(Reference, inputs, list, lambda x: x, device="cpu")
"""], native=False)
    assert (tmp_path / "kernel_model_arguments.py").is_file()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={name: value for name, value in os.environ.items() if name != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["PASS", "FAIL: max difference = 1.0"]
