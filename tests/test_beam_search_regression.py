from unittest.mock import Mock

import pytest

from zjlab_agent.optimization.components.searching.history import json_db
from zjlab_agent.optimization.components.searching.history.models import (
    ProgramEntry,
    ProgramMetrics,
)
from zjlab_agent.optimization.components.searching.kernel_identity import ptx_hash_from_cache
from zjlab_agent.optimization.components.searching.strategy.beam_search import (
    BeamSearchStrategy,
)


def test_history_loads_legacy_exports_only_when_requested():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import sys
from zjlab_agent.optimization.components.searching import history

legacy = "zjlab_agent.optimization.components.searching.legacy_attempts"
assert legacy not in sys.modules
assert {"AttemptRecord", "records"} <= set(dir(history))
assert legacy not in sys.modules
from zjlab_agent.optimization.components.searching.history import AttemptRecord, Outcome
assert legacy in sys.modules
assert AttemptRecord is history.records.AttemptRecord is history.AttemptRecord
assert Outcome is history.Outcome
"""], check=True)


def test_legacy_attempt_exports_preserve_record_and_prompt_and_sample_current_store(tmp_path):
    from zjlab_agent.optimization.components.searching.history import AttemptRecord, Outcome
    from zjlab_agent.optimization.components.searching.mutation import SimpleMutator
    from zjlab_agent.optimization.components.searching.sampling import BestSampler

    saved = {
        "id": "old",
        "kernel_code": "old kernel",
        "time_ms": 2.5,
        "outcome": "regressed",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    attempt = AttemptRecord.from_dict(saved)
    assert attempt.outcome is Outcome.REGRESSED
    assert attempt.to_dict() == {**saved, "parent_id": None}
    history = Mock()
    history.get_recent.return_value = [attempt]
    history.get_best.return_value = attempt
    assert SimpleMutator(history).build_prompt(attempt) == (
        "# Optimize this Triton kernel\n"
        "Current performance: 2.5000ms\n"
        "\n## Recent attempts:\n- [regressed] 2.5000ms\n"
        "\n## Kernel:\n```python\nold kernel\n```\n"
    )
    history.get_recent.assert_called_once_with(3)
    assert BestSampler(history).sample_parent() is attempt

    database = json_db.JSONProgramDatabase(tmp_path / "programs.json")
    sampler = BestSampler(database)
    assert sampler.sample_parent() is None
    slow = ProgramEntry("slow", "slow source", ProgramMetrics(2), "problem")
    fast = ProgramEntry("fast", "fast source", ProgramMetrics(1), "problem")
    database.add_program(slow)
    database.add_program(fast)
    assert sampler.sample_parent() is fast
    assert sampler.get_top_inspirations(2) == [fast, slow]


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


def test_history_index_tracks_current_entries_and_preserves_tie_order(tmp_path):
    database = json_db.JSONProgramDatabase(tmp_path / "programs.json")
    first = ProgramEntry("first", "one", ProgramMetrics(3), "problem")
    second = ProgramEntry("second", "two", ProgramMetrics(3), "problem")
    other = ProgramEntry("other", "different", ProgramMetrics(1), "other")

    database.programs = {entry.program_id: entry for entry in (first, second, other)}
    assert database.get_program("second") is second
    assert database.get_program("missing") is None
    assert database.get_top_k(2, "problem") == [first, second]
    assert database.sample_inspirations(2, exclude_ids=["first"], problem_id="problem") == [second]
    database.add_program(ProgramEntry("best", "best", ProgramMetrics(0.5), "problem"))
    assert [entry.program_id for entry in database.get_top_k(3, "problem")] == [
        "best", "first", "second",
    ]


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


def test_corrupt_history_does_not_mutate_loaded_entries(tmp_path):
    path = tmp_path / "programs.json"
    database = json_db.JSONProgramDatabase(path)
    database.add_program(ProgramEntry("existing", "source", ProgramMetrics(8), "problem"))
    path.write_text(
        '{"programs": [{"program_id": "prefix", "kernel_code": "source", "problem_id": "problem"}, {}]}'
    )

    with pytest.raises(KeyError):
        database.load()

    assert [entry.program_id for entry in database.get_all()] == ["existing"]
    assert database.sample_inspirations(0) == []
    with pytest.raises(ValueError, match="negative"):
        database.sample_inspirations(-1)


def test_compiled_identity_preserves_digest_and_beam_survivor(tmp_path):
    fingerprints = []
    for bucket, registers, label in (
        ("bucket_a", ("%r9", "%r2"), "$Lold"),
        ("bucket_b", ("%r7", "%r3"), "$Lother"),
    ):
        cache = tmp_path / bucket
        cache.mkdir()
        dst, src = registers
        (cache / "first.ptx").write_text(
            f".version 8.0\n\t mov.u32 {dst}, {src}; // comment\n{label}: bra {label};\n",
            encoding="utf-8",
        )
        (cache / "second.ptx").write_text(".visible .entry second() {}\n", encoding="utf-8")
        fingerprints.append(ptx_hash_from_cache(cache))

    expected = "de1770f02110a44f14673da72290f41008c0d90ce60813737f7981b56820ca6e"
    assert fingerprints == [expected, expected]
    beam = BeamSearchStrategy(num_top_kernels=2)
    beam.initialize(ProgramEntry("seed", "parent", ProgramMetrics(10), "problem", ptx_hash=expected))
    beam.update_with_results([
        {"success": True, "worker_id": 1, "kernel_code": "new source", "time_ms": 6,
         "ptx_hash": fingerprints[1]},
        {"success": True, "worker_id": 2, "kernel_code": "unknown source", "time_ms": 6},
    ], round_num=1)
    assert [entry.program_id for entry in beam.top_kernels] == ["r1_w1", "r1_w2"]


def test_recorded_strategies_preserve_round_and_plateau_boundaries(caplog):
    import logging

    from zjlab_agent.optimization.components.searching.strategy.greedy import GreedyStrategy

    caplog.set_level(logging.INFO)
    beam = BeamSearchStrategy()
    greedy = GreedyStrategy(max_no_improvement=2)
    assert not beam.should_terminate(2, 3)
    assert beam.should_terminate(3, 3)
    assert not greedy.should_terminate(2, 3)
    assert greedy.should_terminate(3, 3)
    greedy.no_improvement_count = 2
    assert greedy.should_terminate(2, 3)
    assert "Early termination: no improvement for 2 rounds" in caplog.text
