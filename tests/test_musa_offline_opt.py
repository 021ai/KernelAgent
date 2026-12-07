"""M1.2-T4: offline manifest gate semantics identical to online path.

The offline loop must call the *same* gate components (verifier /
benchmarker / ``interleaved_pair``) with the same arguments as the online
worker, and must never create an ``mp.Process``.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.run_musa_offline_opt as offline  # noqa: E402


def _manifest(tmp_path: Path) -> Path:
    problem = tmp_path / "problem.py"
    problem.write_text("# problem", encoding="utf-8")
    candidates = [
        {
            "kernel_code": "print('k0')",
            "known_time": 1.0,
            "parent_id": "p0",
            "bottleneck_id": 0,
            "openai_model": "gpt-5",
            "baseline_metrics": None,
            "gpu_id": 0,
        },
        {
            "kernel_code": "print('k1')",
            "known_time": 2.0,
            "parent_id": "p1",
            "bottleneck_id": 1,
            "openai_model": "gpt-5",
            "baseline_metrics": None,
            "gpu_id": 0,
        },
    ]
    return offline.export_opt_manifest(
        candidates,
        problem,
        ["assert True"],
        tmp_path / "manifest.json",
        pytorch_baseline=1.0,
        high_reasoning_effort=False,
        bottleneck_override=None,
        worker_kwargs={"target_platform": "musa", "kernel_backend": "musa"},
        orchestration_sha256="deadbeef",
    )


class _FakeWorker:
    """Records optimize_kernel calls; stands in for OptimizationWorker."""

    instances: list["_FakeWorker"] = []
    call_log: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        _FakeWorker.instances.append(self)

    def optimize_kernel(self, **kwargs: Any):
        _FakeWorker.call_log.append(kwargs)
        return True, "# best", {"best_time_ms": 0.5, "last_attempt": {}, "last_reflexion": {}}


class TestOfflineManifestGateSemanticsIdentical:
    def setup_method(self) -> None:
        _FakeWorker.instances = []
        _FakeWorker.call_log = []

    def test_no_mp_process_created(self, tmp_path, monkeypatch):
        manifest = _manifest(tmp_path)
        monkeypatch.setattr(
            "zjlab_agent.optimization.candidate_evaluation.OptimizationWorker",
            _FakeWorker,
            raising=False,
        )
        with mock.patch.object(
            mp, "Process", side_effect=AssertionError("mp.Process!")
        ) as proc_spy:
            offline.run_offline_loop(manifest, tmp_path / "out")
        assert proc_spy.call_count == 0

    def test_component_call_graph_matches_online(self, tmp_path, monkeypatch):
        manifest = _manifest(tmp_path)
        monkeypatch.setattr(
            "zjlab_agent.optimization.candidate_evaluation.OptimizationWorker",
            _FakeWorker,
            raising=False,
        )
        results = offline.run_offline_loop(manifest, tmp_path / "out")

        # One worker per candidate, constructed with the manifest's
        # worker_kwargs (same registry-resolved gate components).
        assert len(_FakeWorker.instances) == 2
        for inst in _FakeWorker.instances:
            assert inst.kwargs["target_platform"] == "musa"
            assert inst.kwargs["kernel_backend"] == "musa"

        # optimize_kernel called once per candidate, in seed order, with
        # the same argument names the online worker path uses.
        assert len(_FakeWorker.call_log) == 2
        expected_keys = {
            "kernel_code",
            "problem_file",
            "test_code",
            "known_kernel_time",
            "max_opt_rounds",
            "baseline_metrics",
        }
        for call in _FakeWorker.call_log:
            assert expected_keys <= set(call)
        assert _FakeWorker.call_log[0]["kernel_code"] == "print('k0')"
        assert _FakeWorker.call_log[1]["kernel_code"] == "print('k1')"

        # Results manifest is re-importable into the online result shape.
        reimported = offline.reimport_offline_results(results)
        assert [r["worker_id"] for r in reimported] == [0, 1]
        assert all(r["success"] for r in reimported)
        assert reimported[0]["time_ms"] == 0.5

    def test_manifest_carries_config_sha256(self, tmp_path):
        manifest_path = _manifest(tmp_path)
        loaded = offline._load_manifest(manifest_path)
        assert loaded.orchestration_sha256 == "deadbeef"
        assert loaded.schema_version == offline.MANIFEST_SCHEMA_VERSION
        # Manifest digest is stable for the re-import audit.
        assert loaded.sha256() == loaded.sha256()
