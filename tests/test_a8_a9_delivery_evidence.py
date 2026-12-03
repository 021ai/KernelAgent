"""A8/A9: the two delivery-evidence forms that were reported as never firing.

Both were already implemented in ``opt_manager``; these tests pin the behaviour
so a future refactor cannot silently drop the ``best_time_ms`` payload (A8) or
the seed ``adopted`` outcome (A9).
"""

import json

import pytest

from triton_kernel_agent.experience.export.certify import (
    DELIVERY_BEST_KERNEL, DELIVERY_PARENT_REF, DELIVERY_SEED_ADOPTED,
    _delivery_evidence,
)


def _store(tmp_path):
    from triton_kernel_agent.experience import SQLiteExperienceStore
    return SQLiteExperienceStore(tmp_path / "memory.sqlite3")


def _seed_attempt(store, *, kernel_ms, attempt_local="a1"):
    """Write one verified attempt with a single aggregate measurement."""
    from triton_kernel_agent.experience import ExperienceRecord, OperatorSignature
    record = ExperienceRecord(
        id=attempt_local,
        signature=OperatorSignature("elementwise", dtypes=("float32",), shapes=((128,),)),
        platform="musa", kernel_backend="musa", direction="forward",
        outcome="improved", verified=True, kernel_code="candidate",
        baseline_time_ms=1.0, kernel_time_ms=kernel_ms,
        baseline_samples_ms=(1.0, 1.0, 1.0),
        kernel_samples_ms=(kernel_ms, kernel_ms, kernel_ms),
        hardware="test-gpu",
    )
    run_id = store.add_online(record, session_id="s1")
    return run_id, f"{run_id}:{attempt_local}"


def _event(store, *, stage, outcome):
    from triton_kernel_agent.experience import OperatorSignature
    event_id = store.log_retrieval(
        session_id="s1", stage=stage,
        signature=OperatorSignature("elementwise", dtypes=("float32",), shapes=((128,),)),
        records=[], seeds=[],
    )
    store.set_retrieval_outcome(event_id, outcome)
    return event_id


def test_best_kernel_landed_matches_on_exact_best_time(tmp_path):
    store = _store(tmp_path)
    _, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization",
           outcome={"success": True, "best_time_ms": 0.5})
    with store._connect() as connection:
        assert _delivery_evidence(connection, attempt_id, attempt_id.split(":")[0]) == \
            DELIVERY_BEST_KERNEL


def test_best_kernel_landed_rejects_a_near_miss(tmp_path):
    store = _store(tmp_path)
    _, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization",
           outcome={"success": True, "best_time_ms": 0.500001})
    with store._connect() as connection:
        assert _delivery_evidence(connection, attempt_id, attempt_id.split(":")[0]) == ""


def test_best_kernel_landed_requires_a_successful_event(tmp_path):
    store = _store(tmp_path)
    _, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization",
           outcome={"success": False, "best_time_ms": 0.5})
    with store._connect() as connection:
        assert _delivery_evidence(connection, attempt_id, attempt_id.split(":")[0]) == ""


def test_seed_adopted_outcome_is_recognised(tmp_path):
    store = _store(tmp_path)
    _, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization_seed",
           outcome={"adopted": True, "decision": "adopted"})
    with store._connect() as connection:
        assert _delivery_evidence(connection, attempt_id, attempt_id.split(":")[0]) == \
            DELIVERY_SEED_ADOPTED


@pytest.mark.parametrize("decision", [
    "not_faster", "inconclusive", "invalid_benchmark",
    "verification_failed", "trial_error",
])
def test_seed_not_adopted_is_not_delivery_evidence(tmp_path, decision):
    store = _store(tmp_path)
    _, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization_seed",
           outcome={"adopted": False, "decision": decision})
    with store._connect() as connection:
        assert _delivery_evidence(connection, attempt_id, attempt_id.split(":")[0]) == ""


def test_parent_ref_form_still_wins_over_the_other_forms(tmp_path):
    store = _store(tmp_path)
    run_id, attempt_id = _seed_attempt(store, kernel_ms=0.5)
    _event(store, stage="optimization_seed", outcome={"adopted": True})
    with store._connect() as connection:
        connection.execute(
            "INSERT INTO experiment_attempts (id, run_id, parent_id, parent_ref,"
            " source_hash, kernel_code, action, config_changes_json, outcome,"
            " verified, error_message, created_at, decision_json)"
            " VALUES (?, ?, NULL, ?, '', 'child', '', '{}', 'improved', 1, '',"
            " '2026-01-01T00:00:00+00:00', '{}')",
            (f"{run_id}:child", run_id, attempt_id),
        )
        assert _delivery_evidence(connection, attempt_id, run_id) == DELIVERY_PARENT_REF