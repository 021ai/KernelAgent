"""M1.2-T5: WorkerManager generation workers use the platform ctx.

musa → Event/Queue/Process all come from the spawn context; cuda stays
bit-for-bit with the pre-M1.2 global default; success_event semantics hold.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zjlab_agent.verification.parallel_verification import WorkerManager  # noqa: E402


def _make_manager(platform: str, tmp_path: Path) -> WorkerManager:
    return WorkerManager(
        num_workers=1,
        max_rounds=1,
        log_dir=str(tmp_path),
        openai_model="gpt-5",
        target_platform=platform,
        kernel_backend="triton",
    )


class TestGenerationWorkersUsePlatformCtx:
    def test_musa_event_queue_from_spawn_ctx(self, tmp_path):
        mgr = _make_manager("musa", tmp_path)
        assert mgr._mp_primitives.method == "spawn"
        spawn_ctx = mp.get_context("spawn")
        assert mgr._mp_primitives.ctx == spawn_ctx
        # Event/Queue/Process factories are the spawn ctx's own.
        assert mgr._mp_primitives.Event.__self__ is spawn_ctx
        assert mgr._mp_primitives.Queue.__self__ is spawn_ctx
        assert mgr._mp_primitives.Process is spawn_ctx.Process

    def test_cuda_matches_pre_m12_global_default(self, tmp_path):
        # Regression anchor: cuda keeps the global default context and the
        # module-level factories (bit-for-bit pre-M1.2 behaviour).
        mgr = _make_manager("cuda", tmp_path)
        assert mgr._mp_primitives.method == "default"
        assert mgr._mp_primitives.ctx == mp.get_context()
        assert mgr._mp_primitives.Event is mp.Event
        assert mgr._mp_primitives.Queue is mp.Queue
        assert mgr._mp_primitives.Process is mp.Process

    def test_success_event_semantics_preserved(self, tmp_path):
        mgr = _make_manager("musa", tmp_path)
        # success_event starts clear, can be set/cleared (semantics hold).
        assert not mgr.success_event.is_set()
        mgr.success_event.set()
        assert mgr.success_event.is_set()
        mgr.success_event.clear()
        assert not mgr.success_event.is_set()


def test_spawned_verification_isolated_between_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNELAGENT_MP_METHOD", "spawn")
    monkeypatch.setenv("KA_PROCESS_USE_SYS_EXECUTABLE", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_RELAY_URL", raising=False)
    manager = _make_manager("cuda", tmp_path)
    manager.test_timeout_s = 45
    candidate = "def kernel_function(x): return x + 1\n"
    test = "from kernel import kernel_function\nassert kernel_function(3) == 4\n"

    result = manager.run_verification([candidate], [test], "add one")
    assert result["kernel_code"] == candidate
    assert result["rounds"] == 1
    assert manager.success_event.is_set()
    assert all(not process.is_alive() for process in manager.workers)

    assert manager.run_verification([], [test], "no seeds") is None
    assert not manager.success_event.is_set()
    assert manager.result_queue is None
    manager.cleanup()


def test_generation_cleanup_closes_log_files_and_allows_reuse(tmp_path):
    from logging import FileHandler

    from zjlab_agent.artifacts.run_logging import timed_run_logger
    from zjlab_agent.generation.kernel_generation import KernelGenerationAgent

    agent = KernelGenerationAgent.__new__(KernelGenerationAgent)
    agent.manager = _make_manager("cuda", tmp_path)
    agent.logger = timed_run_logger("test-agent", tmp_path, "agent")
    handlers = [
        handler
        for logger in (agent.logger, agent.manager.logger)
        for handler in logger.handlers if isinstance(handler, FileHandler)
    ]
    assert len(handlers) == 2

    try:
        agent.cleanup()
        agent.cleanup()
        assert agent.manager.result_queue is None
        assert all(handler.stream is None for handler in handlers)

        agent.logger.info("agent reused")
        agent.manager.logger.info("manager reused")
        for handler in handlers:
            assert "reused" in Path(handler.baseFilename).read_text()
    finally:
        agent.cleanup()


def test_failed_worker_start_stops_workers_before_removing_workdirs(tmp_path):
    from dataclasses import replace
    from unittest.mock import Mock

    import pytest

    manager = _make_manager("cuda", tmp_path)
    manager.num_workers = 2
    workdirs = []
    first = Mock(pid=123)
    second = Mock()
    second.start.side_effect = OSError("worker startup failed")
    first.is_alive.side_effect = [True, False]

    def make_process(*, target, args):
        job, event, results = args
        assert event is manager.success_event
        assert results is manager.result_queue
        workdirs.append(job.workdir)
        return [first, second][len(workdirs) - 1]

    def terminate():
        assert all(path.is_dir() for path in workdirs)

    first.terminate.side_effect = terminate
    manager._mp_primitives = replace(manager._mp_primitives, Process=make_process)

    with pytest.raises(OSError, match="worker startup failed"):
        manager.run_verification(["first", "second"], ["pass"], "")

    first.terminate.assert_called_once()
    assert first.join.call_count == 2
    assert manager.result_queue is None
    assert all(not path.exists() for path in workdirs)


def test_spawned_test_can_return_large_output(tmp_path):
    import logging

    from zjlab_agent.verification.test_process import run_test_scripts

    script = tmp_path / "large_output.py"
    script.write_text(
        "import sys\n"
        "sys.stdout.write('a' * 1_000_000)\n"
        "sys.stderr.write('diagnostic')\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )

    success, stdout, stderr = run_test_scripts(logging.getLogger(__name__), tmp_path, [script])

    assert success
    assert stdout == "a" * 1_000_000
    assert stderr == "diagnostic"


def test_workdir_allocation_failure_releases_earlier_workspace(tmp_path, monkeypatch):
    import pytest

    from zjlab_agent.verification import parallel_verification

    manager = _make_manager("musa", tmp_path)
    manager.num_workers = 2
    original_factory = parallel_verification.tempfile.TemporaryDirectory
    allocated = []

    def allocate(*, prefix):
        if allocated:
            raise OSError("disk full")
        workspace = original_factory(prefix=prefix, dir=tmp_path)
        allocated.append(Path(workspace.name))
        return workspace

    monkeypatch.setattr(parallel_verification.tempfile, "TemporaryDirectory", allocate)
    try:
        with pytest.raises(OSError, match="disk full"), manager.temp_workdirs():
            pytest.fail("allocation unexpectedly succeeded")
        assert allocated and not allocated[0].exists()
    finally:
        manager.cleanup()
