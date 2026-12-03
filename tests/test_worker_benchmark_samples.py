import json
import logging
from types import SimpleNamespace

from triton_kernel_agent.kernel_backend import KernelBundle
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationOrchestrator,
)
from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as module


class _Lock:
    def acquire(self):
        pass

    def release(self):
        pass


def test_worker_benchmark_preserves_timing_windows(tmp_path, monkeypatch):
    def fake_run(cmd, **_kwargs):
        output = cmd[cmd.index("--json") + 1]
        with open(output, "w", encoding="utf-8") as stream:
            json.dump({"kernels": {"candidate": {
                "time_ms": 9.0, "samples_ms": [0.12, 0.10, 0.11],
            }}}, stream)
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "ptx_hash_from_cache", lambda _path: None)
    benchmarker = module.Benchmark(
        logger=logging.getLogger(__name__), artifacts_dir=tmp_path,
        benchmark_lock=_Lock(),
    )
    result = benchmarker.benchmark_kernel(
        tmp_path / "candidate.py", tmp_path / "problem.py"
    )
    assert result["time_ms"] == 0.11
    assert result["samples_ms"] == [0.12, 0.10, 0.11]


def test_worker_benchmark_accepts_legacy_single_time(tmp_path, monkeypatch):
    def fake_run(cmd, **_kwargs):
        output = cmd[cmd.index("--json") + 1]
        with open(output, "w", encoding="utf-8") as stream:
            json.dump({"kernels": {"candidate": {"time_ms": 0.25}}}, stream)
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "ptx_hash_from_cache", lambda _path: None)
    benchmarker = module.Benchmark(
        logger=logging.getLogger(__name__), artifacts_dir=tmp_path,
        benchmark_lock=_Lock(),
    )
    result = benchmarker.benchmark_kernel(
        tmp_path / "candidate.py", tmp_path / "problem.py"
    )
    assert result["time_ms"] == 0.25
    assert result["samples_ms"] == []


def test_paired_native_bundles_keep_parent_and_candidate_separate(tmp_path):
    sources = []

    def fake_benchmark(kernel_file, _problem_file):
        source = kernel_file.read_text(encoding="utf-8")
        sources.append((kernel_file, source))
        latency = 0.2 if "parent" in source else 0.1
        return {"time_ms": latency, "samples_ms": [latency] * 3}

    def bundle(marker):
        return KernelBundle({
            "kernel.py": f"# {marker}\n",
            "binding.cpp": f"// {marker}\n",
            "kernel.mu": f"// {marker}\n",
            "setup.py": f"# {marker}\n",
        }).render_for_prompt()

    worker = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    worker.artifact_dir = tmp_path
    worker.logger = logging.getLogger(__name__)
    worker.benchmarker = SimpleNamespace(benchmark_kernel=fake_benchmark)
    parent, candidate = worker._benchmark_paired_candidate(
        bundle("parent"), bundle("candidate"), tmp_path / "problem.py", 1,
    )
    assert parent["time_ms"] == 0.2
    assert candidate["time_ms"] == 0.1
    assert [source for _, source in sources] == ["# parent\n", "# candidate\n"]
    assert sources[0][0].parent != sources[1][0].parent
    assert (sources[0][0].parent / "kernel.mu").read_text() == "// parent\n"
    assert (sources[1][0].parent / "kernel.mu").read_text() == "// candidate\n"


def _coverage_worker(tmp_path, *, checked_cases):
    """Build an orchestrator whose paired benchmark reports a real speedup."""
    from triton_kernel_agent.measurement_policy import BLOCKS, WINDOWS, compare

    schedule = [
        {"block": block, "role": role}
        for block in range(BLOCKS)
        for role in (("parent", "candidate") if block % 2 == 0
                     else ("candidate", "parent"))
    ]

    def _result(latency):
        samples = [latency] * (BLOCKS * WINDOWS)
        return {
            "time_ms": latency,
            "samples_ms": samples,
            "case_measurements": [{
                "case_key": "case-0",
                "inputs": {"shape": [4, 4]},
                "time_ms": latency,
                "samples_ms": samples,
            }],
        }

    def fake_pair(_parent_file, _candidate_file, _problem_file):
        parent = _result(0.2)
        candidate = _result(0.1)
        candidate["comparison"] = {
            **compare(parent["samples_ms"], candidate["samples_ms"],
                      interleaved=True),
            "measurement_schedule": schedule,
        }
        return parent, candidate

    worker = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    worker.artifact_dir = tmp_path
    worker.logger = logging.getLogger(__name__)
    worker.benchmarker = SimpleNamespace(benchmark_pair=fake_pair)
    worker.verification_worker = SimpleNamespace(last_case_results=checked_cases)
    return worker


def test_coverage_gate_keeps_measured_timings(tmp_path):
    """A4: the coverage gate may veto adoption, never erase the measurement."""
    worker = _coverage_worker(tmp_path, checked_cases=[])
    parent, candidate = worker._benchmark_paired_candidate(
        "# parent\n", "# candidate\n", tmp_path / "problem.py", 1,
    )
    assert parent["time_ms"] == 0.2
    # The measured latency survives; it is no longer replaced by ``inf``.
    assert candidate["time_ms"] == 0.1
    assert candidate["samples_ms"] == [0.1] * 15
    # The real comparison conclusion survives untouched.
    assert candidate["comparison"]["status"] == "faster"
    assert candidate["comparison"]["adopt"] is True
    # The veto lives in its own field instead of overwriting the conclusion.
    assert candidate["coverage_gate"] == {
        "passed": False, "reason": "verification_coverage_mismatch",
    }


def test_coverage_gate_passes_when_cases_agree(tmp_path):
    contract = {"shape": [4, 4]}
    worker = _coverage_worker(tmp_path, checked_cases=[
        {"case_key": "case-0", "status": "passed", "contract": contract},
    ])
    _parent, candidate = worker._benchmark_paired_candidate(
        "# parent\n", "# candidate\n", tmp_path / "problem.py", 1,
    )
    assert candidate["coverage_gate"] == {"passed": True, "reason": ""}
    assert candidate["comparison"]["status"] == "faster"
    assert candidate["comparison"]["adopt"] is True


def test_coverage_gate_failure_still_certifies_robust_gain(tmp_path):
    """A4 + gate-2: a vetoed adoption must still satisfy ``_robust_gain``."""
    from triton_kernel_agent.experience.evidence import observe_attempt
    from triton_kernel_agent.experience.export.certify import _robust_gain
    from triton_kernel_agent.experience.models import ExperienceRecord

    worker = _coverage_worker(tmp_path, checked_cases=[])
    parent, candidate = worker._benchmark_paired_candidate(
        "# parent\n", "# candidate\n", tmp_path / "problem.py", 1,
    )
    record = ExperienceRecord(
        id="run:0", signature=None, platform="musa", kernel_backend="triton",
        outcome="improved", kernel_code="# candidate\n", verified=True,
        baseline_time_ms=parent["time_ms"],
        baseline_samples_ms=tuple(parent["samples_ms"]),
        kernel_time_ms=candidate["time_ms"],
        kernel_samples_ms=tuple(candidate["samples_ms"]),
        comparison=candidate["comparison"],
    )
    decision = observe_attempt(record)
    assert decision["candidate_ms"] == 0.1
    assert decision["noise_aware_comparison"]["status"] == "faster"
    assert _robust_gain(decision) is True
