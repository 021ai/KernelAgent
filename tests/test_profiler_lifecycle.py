"""Exercise report publication and retry boundaries without a CUDA device."""

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from zjlab_agent.optimization.components.profiling import kernel_profiler
from zjlab_agent.performance.profiler import ncu_profiler
from zjlab_agent.performance.profiler.report import profiling_slot


def test_ncu_only_publishes_a_fresh_complete_csv(tmp_path, monkeypatch):
    benchmark = tmp_path / "wrapper.py"
    binary = tmp_path / "ncu"
    benchmark.touch()
    binary.touch()
    final = tmp_path / "ncu_output.csv"
    final.write_bytes(b"old" * 50)

    def capture(command, **kwargs):
        candidate = next(item.removeprefix("--log-file=") for item in command if item.startswith("--log-file="))
        assert Path(candidate) != final
        assert "--launch-skip=3" in command
        if produce_report:
            Path(candidate).write_bytes(b"new" * 50)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    produce_report = False
    monkeypatch.delenv("KERNELAGENT_NCU_USE_SUDO", raising=False)
    monkeypatch.setattr(ncu_profiler.subprocess, "run", capture)
    with pytest.raises(RuntimeError, match="did not create output CSV"):
        ncu_profiler.profile_triton_kernel(benchmark, tmp_path, ncu_bin=str(binary), launch_skip=3)
    assert final.read_bytes() == b"old" * 50
    assert not list(tmp_path.glob(".ncu-*"))

    produce_report = True
    assert ncu_profiler.profile_triton_kernel(benchmark, tmp_path, ncu_bin=str(binary), launch_skip=3) == final
    assert final.read_bytes() == b"new" * 50


def test_ncu_retry_keeps_lock_until_report_written(tmp_path, monkeypatch):
    semaphore = Mock()
    logger = logging.getLogger("test_ncu_lock")
    profiler = kernel_profiler.KernelProfiler(logger, tmp_path, tmp_path, profiling_semaphore=semaphore)
    profiler.wrapper_factory = Mock()
    timeout = subprocess.TimeoutExpired("ncu", 300)
    process = Mock(side_effect=[timeout, tmp_path / "unused.csv"])
    monkeypatch.setattr(kernel_profiler, "profile_triton_kernel", process)
    monkeypatch.setattr(kernel_profiler, "load_ncu_metrics", lambda *_a, **_k: pd.DataFrame())
    monkeypatch.setattr(kernel_profiler, "metrics_to_prompt", lambda _frame: '{"kernel": {"utilization": 15}}')
    monkeypatch.setattr(kernel_profiler.time, "sleep", Mock())
    monkeypatch.setattr(kernel_profiler, "query_profiler_version", lambda _binary: "Header\nVersion 1.2.3")
    result = profiler.profile_kernel(tmp_path / "kernel.py", tmp_path / "problem.py", 2)
    assert result.metadata.ncu_version == "1.2.3"
    assert json.loads((tmp_path / "round002_ncu_metrics.json").read_text()) == result.to_dict()
    semaphore.acquire.assert_called_once_with(timeout=900)
    semaphore.release.assert_called_once_with()
    kernel_profiler.time.sleep.assert_called_once_with(2)
    assert process.call_count == 2


def test_profiling_slot_releases_only_an_acquired_lock():
    semaphore = Mock()
    semaphore.acquire.side_effect = (False, True)
    with profiling_slot(semaphore, 7) as acquired:
        assert not acquired
    semaphore.release.assert_not_called()
    with pytest.raises(RuntimeError, match="worker failed"):
        with profiling_slot(semaphore, 7) as acquired:
            assert acquired
            raise RuntimeError("worker failed")
    semaphore.release.assert_called_once_with()
