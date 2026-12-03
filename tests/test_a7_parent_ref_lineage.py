"""A7: ``parent_ref`` must point at a real ledger attempt id.

``result["parent_id"]`` is the strategy's round label (``initial`` / ``r1_w0``),
not a ledger key, so the old code wrote labels into ``parent_ref`` and
``certify._delivery_evidence()`` form (a) never matched.  The manager now maps
each program label to the attempt id that measured it.
"""

from types import SimpleNamespace

import pytest

from triton_kernel_agent.experience import OperatorSignature, SQLiteExperienceStore
from triton_kernel_agent.opt_manager import OptimizationManager


def _manager(tmp_path):
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.experience_store = SQLiteExperienceStore(tmp_path / "memory.sqlite3")
    manager._active_experience_signature = OperatorSignature(
        "elementwise", dtypes=("float32",), shapes=((128,),),
        interface={"inputs": [
            {"shape": [128], "dtype": "torch.float32", "stride": [1]},
        ]},
    )
    manager._active_experience_direction = "forward"
    manager.worker_kwargs = {
        "target_platform": "musa", "kernel_backend": "musa", "layout": "contiguous",
    }
    manager.logger = SimpleNamespace(warning=lambda *args: None)
    manager.openai_model = "test-model"
    manager._experience_session_id = "session-a7"
    manager._experience_test_hash = ""
    return manager


def _result(*, round_num, worker_id, parent_id, time_ms):
    return {
        "attempt_kernel_code": f"candidate r{round_num} w{worker_id}",
        "parent_id": parent_id,
        "attempt": {
            "round_num": round_num, "worker_id": worker_id,
            "passed_verification": True, "is_improvement": True,
            "time_before_ms": 1.0, "time_after_ms": time_ms,
            "evidence_baseline_ms": 1.0,
            "baseline_samples_ms": [1.0, 1.0, 1.0],
            "kernel_samples_ms": [time_ms, time_ms, time_ms],
        },
        "reflexion": {},
    }


def _attempts(store):
    with store._connect() as connection:
        return connection.execute(
            "SELECT id, parent_ref FROM experiment_attempts ORDER BY created_at, id"
        ).fetchall()


def test_add_online_with_id_returns_the_ledger_attempt_id(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "memory.sqlite3")
    manager = _manager(tmp_path)
    manager.experience_store = store
    attempt_id = manager._record_measured_start(
        "starting kernel", 1.0, "Benchmarked verified starting kernel",
        samples_ms=[1.0, 1.0, 1.0], program_id="initial",
    )
    rows = _attempts(store)
    assert len(rows) == 1
    assert attempt_id == rows[0][0]
    assert attempt_id.startswith(rows[0][0].split(":")[0] + ":")


def test_second_round_cites_the_first_round_attempt_id(tmp_path):
    manager = _manager(tmp_path)
    manager._record_measured_start(
        "starting kernel", 1.0, "Benchmarked verified starting kernel",
        samples_ms=[1.0, 1.0, 1.0], program_id="initial",
    )
    manager._record_experiences([_result(
        round_num=1, worker_id=0, parent_id="initial", time_ms=0.5,
    )])
    manager._record_experiences([_result(
        round_num=2, worker_id=0, parent_id="r1_w0", time_ms=0.4,
    )])
    rows = dict(_attempts(manager.experience_store))
    by_id = {attempt_id: parent for attempt_id, parent in rows.items()}
    round_two = next(attempt_id for attempt_id in by_id
                     if attempt_id.endswith(":" + manager._lineage_map()["r2_w0"].split(":")[1]))
    assert by_id[round_two] == manager._lineage_map()["r1_w0"]
    # The cited parent must exist as a row, which is what certify form (a) checks.
    assert by_id[round_two] in by_id


def test_unknown_parent_label_keeps_an_empty_parent_ref(tmp_path):
    manager = _manager(tmp_path)
    manager._record_experiences([_result(
        round_num=1, worker_id=0, parent_id="never-measured", time_ms=0.5,
    )])
    rows = _attempts(manager.experience_store)
    assert [parent for _, parent in rows] == [""]


def test_lineage_map_is_created_lazily(tmp_path):
    manager = _manager(tmp_path)
    assert not hasattr(manager, "_attempt_ids_by_program")
    assert manager._lineage_map() == {}
    assert manager._lineage_map() is manager._lineage_map()


def test_measured_start_without_a_store_returns_an_empty_id(tmp_path):
    manager = _manager(tmp_path)
    manager.experience_store = None
    assert manager._record_measured_start("k", 1.0, "a") == ""


def test_historical_seed_is_registered_under_its_program_label(tmp_path):
    manager = _manager(tmp_path)
    attempt_id = manager._record_measured_start(
        "historical kernel", 0.8, "Reverified historical implementation",
        samples_ms=[0.8, 0.8, 0.8], program_id="historical_initial",
    )
    assert manager._lineage_map()["historical_initial"] == attempt_id
    manager._record_experiences([_result(
        round_num=1, worker_id=0, parent_id="historical_initial", time_ms=0.7,
    )])
    parents = [parent for _, parent in _attempts(manager.experience_store)]
    assert attempt_id in parents