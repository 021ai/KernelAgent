from unittest.mock import Mock

import pytest

from triton_kernel_agent.opt_worker_component.searching.history import json_db
from triton_kernel_agent.opt_worker_component.searching.history.models import (
    ProgramEntry,
    ProgramMetrics,
)
from triton_kernel_agent.opt_worker_component.searching.strategy.beam_search import (
    BeamSearchStrategy,
)


def test_expansion_preserves_dispatch_order():
    strategy = BeamSearchStrategy(
        num_top_kernels=3,
        num_expanding_parents=2,
        num_bottlenecks=2,
        models=["first", "second"],
        samples_per_prompt=2,
    )
    seed = ProgramEntry("seed", "source", ProgramMetrics(10), "problem")
    strategy.initialize(seed)
    specs = strategy.select_candidates(1)
    assert len(specs) == strategy.num_workers_needed == 16
    assert all(spec["parent"] is seed for spec in specs)
    assert [
        (spec["kernel_rank"], spec["bottleneck_id"], spec["openai_model"], spec["sample_idx"])
        for spec in specs[:8]
    ] == [
        (0, 1, "first", 0), (0, 1, "first", 1),
        (0, 1, "second", 0), (0, 1, "second", 1),
        (0, 2, "first", 0), (0, 2, "first", 1),
        (0, 2, "second", 0), (0, 2, "second", 1),
    ]
    assert {spec["kernel_rank"] for spec in specs[8:]} == {1}


def test_update_preserves_fingerprints_tie_order_and_history():
    database = Mock()
    strategy = BeamSearchStrategy(num_top_kernels=3, database=database)
    strategy.initialize(ProgramEntry(
        "seed", "parent", ProgramMetrics(10), "problem", ptx_hash="compiled"
    ))
    strategy.update_with_results([
        {"success": True, "worker_id": 0, "kernel_code": "parent", "time_ms": 9},
        {"success": True, "worker_id": 1, "kernel_code": "equivalent", "time_ms": 8,
         "ptx_hash": "compiled", "parent_id": "seed"},
        {"success": True, "worker_id": 2, "kernel_code": "unknown", "time_ms": 6},
        {"success": True, "worker_id": 3, "kernel_code": "unknown", "time_ms": 6},
        {"success": False},
    ], round_num=1)

    assert [entry.program_id for entry in strategy.top_kernels] == [
        "r1_w2", "r1_w3", "r1_w1",
    ]
    written = [call.args[0] for call in database.add_program.call_args_list]
    assert [item.ptx_hash for item in written] == ["compiled", "compiled", None, None]
    assert written[1].parent_id == "seed"
    assert all(item.generation == 1 and item.problem_id == "problem" for item in written)
    database.save.assert_called_once_with()


def test_incomplete_history_write_preserves_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "programs.json"
    database = json_db.JSONProgramDatabase(path)
    original = ProgramEntry("original", "source", ProgramMetrics(10), "problem")
    database.add_program(original)
    database.save()
    original_bytes = path.read_bytes()
    assert json_db.JSONProgramDatabase(path).get_program(original.program_id) == original

    database.add_program(ProgramEntry("new", "update", ProgramMetrics(8), "problem"))

    def fail_during_write(snapshot, stream, **options):
        stream.write('{"programs": [')
        raise OSError("interrupted")

    monkeypatch.setattr(json_db.json, "dump", fail_during_write)
    with pytest.raises(OSError, match="interrupted"):
        database.save()
    assert path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [path]
