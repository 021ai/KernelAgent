"""Tests for the M0 platform smoke suite (scripts/run_platform_smoke.py).

Covers 阶段1_功能模块0 单元测试3 (test_smoke_report_schema_without_gpu)
plus the MUSA-lane semantics from the MUSA 摘录表单 (M0-T2):
- smoke_report.json carries the required fields;
- the musa lane runs with a stubbed generator + stubbed benchmarker
  (CPU 打桩, 真机复核 deferred);
- unregistered stacks (xpu pre-M1.4) degrade to skipped_benchmark;
- the aggregate matrix renders one row per platform and turns red on
  any FAIL.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.run_platform_smoke import (  # noqa: E402
    BENCHMARK_FAIL,
    BENCHMARK_OK,
    BENCHMARK_SKIPPED,
    BENCHMARK_UNAVAILABLE,
    DEFAULT_SMOKE_PROBLEMS_DIR,
    SmokeReport,
    aggregate_smoke_reports,
    run_smoke_suite,
)

REQUIRED_FIELDS = (
    "platform",
    "generation_ok",
    "verification_ok",
    "benchmark_status",
    "benchmark_timings",
    "log_dir",
    "duration_s",
)


def _write_problem(directory: Path, platform: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    problem = directory / f"{platform}.py"
    problem.write_text(
        "import torch\n\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, a, b):\n"
        "        return a + b\n\n"
        "vector_size = 1024\n\n"
        "def get_inputs():\n"
        "    return [torch.randn(vector_size), torch.randn(vector_size)]\n",
        encoding="utf-8",
    )
    return problem


def _stub_generator(success: bool = True, kernel_code: str = "def kernel_function(): pass"):
    calls = []

    def generate(problem_description: str) -> dict:
        calls.append(problem_description)
        if not success:
            return {"success": False, "message": "stub generation failure"}
        return {
            "success": True,
            "kernel_code": kernel_code,
            "worker_id": 0,
            "rounds": 1,
            "session_dir": "",
        }

    generate.calls = calls
    return generate


class _StubBenchmarker:
    """CPU stub for MusaBenchmarker.benchmark_pair (真机复核 deferred)."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.pairs = []

    def benchmark_pair(self, parent, candidate, problem_file):
        self.pairs.append((parent, candidate, problem_file))
        if self.fail:
            raise RuntimeError("stub benchmark failure")
        return (
            {"time_ms": 2.0, "samples_ms": [2.0, 2.0, 2.0]},
            {"time_ms": 1.5, "samples_ms": [1.5, 1.5, 1.5], "hardware": "stub-musa"},
        )


class TestSmokeReportSchema:
    def test_report_has_required_fields(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "musa")
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=problem,
            generator=_stub_generator(),
            benchmarker_factory=lambda: _StubBenchmarker(),
        )
        payload = json.loads(
            (tmp_path / "out" / "smoke_report.json").read_text(encoding="utf-8")
        )
        for name in REQUIRED_FIELDS:
            assert name in payload, f"smoke_report.json missing field {name!r}"
        assert payload["platform"] == "musa"
        assert payload["generation_ok"] is True
        assert payload["verification_ok"] is True
        assert payload["benchmark_status"] == BENCHMARK_OK
        assert payload["benchmark_timings"]["candidate_time_ms"] == 1.5
        assert payload["duration_s"] >= 0.0

    def test_report_passed_property(self):
        ok = SmokeReport(platform="musa", generation_ok=True, verification_ok=True,
                         benchmark_status=BENCHMARK_OK)
        assert ok.passed is True
        skipped = SmokeReport(platform="xpu", generation_ok=True, verification_ok=True,
                              benchmark_status=BENCHMARK_SKIPPED)
        assert skipped.passed is True, "skipped_benchmark must not fail the lane"
        failed = SmokeReport(platform="musa", generation_ok=False)
        assert failed.passed is False


class TestMusaLaneStubbed:
    """M0-T2: musa 档冒烟语义（CPU 打桩）."""

    def test_musa_lane_generation_gate_benchmark(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "musa")
        generator = _stub_generator()
        benchmarker = _StubBenchmarker()
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=problem,
            generator=generator,
            benchmarker_factory=lambda: benchmarker,
        )
        assert report.platform == "musa"
        assert report.generation_ok and report.verification_ok
        assert report.benchmark_status == BENCHMARK_OK
        # The stubbed benchmarker received the generated kernel and the
        # fixed problem file (生成→门禁→benchmark_pair 一次).
        assert len(generator.calls) == 1
        parent, candidate, problem_file = benchmarker.pairs[0]
        assert parent == candidate == "def kernel_function(): pass"
        assert Path(problem_file) == problem

    def test_musa_lane_generation_failure_fails_lane(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "musa")
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=problem,
            generator=_stub_generator(success=False),
            benchmarker_factory=lambda: _StubBenchmarker(),
        )
        assert report.generation_ok is False
        assert report.verification_ok is False
        assert report.passed is False
        assert "stub generation failure" in report.error

    def test_musa_lane_benchmark_failure_fails_lane(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "musa")
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=problem,
            generator=_stub_generator(),
            benchmarker_factory=lambda: _StubBenchmarker(fail=True),
        )
        assert report.generation_ok is True
        # Generation passed but the benchmark blew up: a real lane failure
        # (fail), not a degradation (unavailable/skipped).
        assert report.benchmark_status == BENCHMARK_FAIL
        assert report.passed is False
        assert "stub benchmark failure" in report.error

    def test_musa_lane_skips_benchmark_when_requested(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "musa")
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=problem,
            generator=_stub_generator(),
            run_benchmark=False,
        )
        assert report.benchmark_status == BENCHMARK_UNAVAILABLE
        assert report.passed is True

    def test_benchmark_inf_timings_fail_the_lane(self, tmp_path):
        """E-008: a silent inf timing must not be reported as benchmark ok."""

        class _InfBenchmarker:
            def benchmark_pair(self, parent, candidate, problem_file):
                return ({"time_ms": float("inf")}, {"time_ms": float("inf")})

        problem = _write_problem(tmp_path / "problems", "musa")
        report = run_smoke_suite(
            "musa", tmp_path / "out", smoke_problem=problem,
            generator=_stub_generator(),
            benchmarker_factory=lambda: _InfBenchmarker(),
        )
        assert report.benchmark_status == BENCHMARK_FAIL
        assert report.passed is False
        text = (tmp_path / "out" / "smoke_report.json").read_text(encoding="utf-8")
        assert "Infinity" not in text
        assert json.loads(text)["benchmark_timings"]["candidate_time_ms"] is None

    def test_missing_problem_file_reports_error(self, tmp_path):
        report = run_smoke_suite(
            "musa",
            tmp_path / "out",
            smoke_problem=tmp_path / "nonexistent.py",
            generator=_stub_generator(),
        )
        assert report.generation_ok is False
        assert report.passed is False
        assert "smoke problem not found" in report.error


class TestPendingPlatformDegrades:
    """xpu pre-M1.4: unregistered stack → skipped_benchmark, not FAIL."""

    def test_xpu_lane_degrades_to_skipped(self, tmp_path):
        problem = _write_problem(tmp_path / "problems", "xpu")
        report = run_smoke_suite(
            "xpu",
            tmp_path / "out",
            smoke_problem=problem,
            generator=_stub_generator(),
            # No benchmarker_factory: the default factory must return None
            # for pending platforms.
        )
        assert report.generation_ok is True
        assert report.benchmark_status == BENCHMARK_SKIPPED
        assert report.passed is True

    def test_unknown_platform_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown platform"):
            run_smoke_suite("rocm", tmp_path / "out", generator=_stub_generator())


class TestAggregateSmokeReports:
    def test_matrix_renders_all_platform_rows(self, tmp_path):
        reports = [
            SmokeReport(platform="cuda", generation_ok=True, verification_ok=True,
                        benchmark_status=BENCHMARK_OK,
                        benchmark_timings={"candidate_time_ms": 1.25},
                        duration_s=12.0, log_dir="/tmp/cuda"),
            SmokeReport(platform="musa", generation_ok=True, verification_ok=True,
                        benchmark_status=BENCHMARK_OK,
                        benchmark_timings={"candidate_time_ms": 1.5},
                        duration_s=15.0, log_dir="/tmp/musa"),
            SmokeReport(platform="xpu", generation_ok=True, verification_ok=True,
                        benchmark_status=BENCHMARK_SKIPPED, duration_s=9.0),
        ]
        out_md = tmp_path / "smoke_matrix.md"
        path = aggregate_smoke_reports(reports, out_md)
        text = path.read_text(encoding="utf-8")
        for platform in ("cuda", "musa", "xpu"):
            assert f"| {platform} |" in text
        assert "skipped" in text
        assert "ALL GREEN" in text

    def test_matrix_red_when_any_lane_fails(self, tmp_path):
        reports = [
            SmokeReport(platform="cuda", generation_ok=True, verification_ok=True,
                        benchmark_status=BENCHMARK_OK),
            SmokeReport(platform="musa", generation_ok=False, error="boom"),
        ]
        out_md = tmp_path / "smoke_matrix.md"
        aggregate_smoke_reports(reports, out_md)
        text = out_md.read_text(encoding="utf-8")
        assert "HAS FAILURES" in text

    def test_matrix_escapes_pipe_in_error(self, tmp_path):
        reports = [
            SmokeReport(platform="musa", generation_ok=False, error="a|b"),
        ]
        out_md = tmp_path / "smoke_matrix.md"
        aggregate_smoke_reports(reports, out_md)
        text = out_md.read_text(encoding="utf-8")
        assert "a\\|b" in text

    def test_roundtrip_from_dict(self, tmp_path):
        reports = [
            SmokeReport(platform="musa", generation_ok=True, verification_ok=True,
                        benchmark_status=BENCHMARK_OK,
                        benchmark_timings={"candidate_time_ms": 1.5},
                        duration_s=3.0),
        ]
        out_md = tmp_path / "smoke_matrix.md"
        aggregate_smoke_reports(reports, out_md)
        payload = json.loads(json.dumps(reports[0].to_dict()))
        restored = SmokeReport.from_dict(payload)
        assert restored == reports[0]
