import json
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zjlab_agent.fusion import orchestrator
from zjlab_agent.fusion.config import OrchestratorConfig


@pytest.mark.parametrize(("winner", "archive", "reason", "expected"), [
    ("worker_01", "winner.tar.gz", "verified", 0),
    ("worker_01", None, "verified", 6),
    (None, None, "canceled by signal", 5),
    (None, None, "candidates exhausted", 4),
])
def test_fusion_cli_preserves_outcome_exit_codes(tmp_path, monkeypatch, winner, archive, reason, expected):
    from zjlab_agent.fusion import cli

    problem = tmp_path / "problem.py"
    problem.write_text("class Model: pass\n")
    monkeypatch.setattr(cli, "FUSE_BASE_DIR", tmp_path / "runs")
    monkeypatch.setattr(cli.mp, "set_start_method", Mock())
    summary = SimpleNamespace(winner_worker_id=winner, artifact_path=archive, reason=reason)
    monkeypatch.setattr(cli, "Orchestrator", Mock(return_value=SimpleNamespace(run=lambda: summary)))
    assert cli.main(["run", "--problem", str(problem)]) == expected


def _winning_process(config, problem_path, winners, canceled, console):
    if config.worker_id != "worker_01":
        canceled.wait(timeout=10)
        return
    artifact = config.workspace_dir / "artifacts"
    iteration = artifact / "iteration_1"
    iteration.mkdir(parents=True)
    (iteration / "code.py").write_text("combined = True\n")
    winners.put({
        "worker_id": config.worker_id, "iter": 1, "validator": "test",
        "artifacts_dir": str(artifact),
    })


def _create_orchestrator(tmp_path):
    config = OrchestratorConfig(
        problem_path=tmp_path / "problem.py", model="offline",
        workers=2, stream_mode="none", target_platform="musa",
    )
    return orchestrator.Orchestrator(
        config, tmp_path, tmp_path / "workers", tmp_path / "orchestrator"
    )


def test_musa_spawn_collects_winner_and_packages_only_its_files(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator, "_worker_process_main", _winning_process)
    run = _create_orchestrator(tmp_path)
    assert run._mp.method == "spawn"

    summary = run.run()

    assert summary.winner_worker_id == "worker_01"
    assert summary.reason == "pass via test at iter 1"
    with tarfile.open(summary.artifact_path) as archive:
        assert archive.getnames() == ["code.py"]
        assert archive.extractfile("code.py").read() == b"combined = True\n"
    assert json.loads((run.orchestrator_dir / "summary.json").read_text())["reason"] == summary.reason

    run.cfg.workers = 0
    assert run.run().reason == "no_passing_solution"


def test_startup_failure_stops_started_workers_and_closes_queue(tmp_path, monkeypatch):
    run = _create_orchestrator(tmp_path)
    process = Mock()
    process.is_alive.side_effect = [True, False]
    channel = Mock()

    def fail_second(config, winners, console):
        if config.worker_id == "worker_02":
            raise OSError("cannot start worker")
        return process

    monkeypatch.setattr(run, "_launch", fail_second)
    monkeypatch.setattr(run, "_mp", Mock(Queue=Mock(return_value=channel)))

    with pytest.raises(OSError, match="cannot start worker"):
        run.run()

    assert run.cancel_event.is_set()
    process.terminate.assert_called_once()
    process.join.assert_called_once()
    channel.close.assert_called_once()
    channel.join_thread.assert_called_once()


def test_registration_exposes_complete_digest_to_concurrent_workers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from zjlab_agent.fusion.dedup import register_digest

    count = 8
    barrier = Barrier(count)
    fingerprint = "a" * 64

    def register(worker_id):
        barrier.wait(timeout=5)
        return register_digest(tmp_path, fingerprint, worker_id, 1)

    worker_ids = [f"worker_{index}" for index in range(count)]
    with ThreadPoolExecutor(max_workers=count) as workers:
        results = dict(zip(worker_ids, workers.map(register, worker_ids)))
    winner, = [name for name, result in results.items() if result == ("unique", None)]
    assert {value for name, value in results.items() if name != winner} == {
        ("duplicate_cross_worker", winner),
    }
    assert register_digest(tmp_path, fingerprint, winner, 2) == ("duplicate_same_worker", winner)
    assert [path.name for path in tmp_path.iterdir()] == [f"{fingerprint}.json"]


def test_fusion_snapshot_preserves_complete_state_on_write_error(tmp_path, monkeypatch):
    from zjlab_agent.artifacts import files

    target = tmp_path / "state.json"
    files.write_json_snapshot(target, {"iter_index": 2})
    previous = target.read_bytes()

    def interrupted_write(value, stream, **options):
        stream.write('{"iter_index":')
        raise OSError("write interrupted")

    monkeypatch.setattr(files.json, "dump", interrupted_write)
    with pytest.raises(OSError, match="write interrupted"):
        files.write_json_snapshot(target, {"iter_index": 3})
    assert target.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [target]
