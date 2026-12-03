"""A6: the aggregate suite score is stored under two spellings.

``_record_observation`` writes ``case_key='aggregate-unspecified'`` while older
and imported rows use ``case_key='default'``.  Both name the same single
aggregate point, so the ``experience_cases`` view and the candidate-retrieval
query must accept either spelling instead of projecting NULL timings.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from triton_kernel_agent.experience import OperatorSignature, SQLiteExperienceStore
from triton_kernel_agent.experience.models import ExperienceRecord


def _record(**overrides):
    payload = {
        "id": "a1",
        "signature": OperatorSignature("matmul", dtypes=("float16",)),
        "platform": "musa",
        "kernel_backend": "triton",
        "outcome": "improved",
        "kernel_code": "# candidate\n",
        "verified": True,
        "baseline_time_ms": 0.2,
        "kernel_time_ms": 0.1,
        "direction": "forward",
    }
    payload.update(overrides)
    return ExperienceRecord(**payload)


def _insert_measurement(store, attempt_id, case_key, baseline, kernel):
    with store._connect() as connection:
        connection.execute(
            "INSERT INTO experiment_measurements ("
            " id, attempt_id, case_key, inputs_json, baseline_ms, kernel_ms,"
            " verified, samples_json, baseline_samples_json, benchmark_json,"
            " created_at) VALUES (?, ?, ?, '{}', ?, ?, 1, '[]', '[]', '{}',"
            " '2026-01-01T00:00:00+00:00')",
            (f"{attempt_id}:{case_key}", attempt_id, case_key, baseline, kernel),
        )


def _view_row(store, attempt_id):
    with store._connect() as connection:
        return connection.execute(
            "SELECT baseline_time_ms, kernel_time_ms FROM experience_cases"
            " WHERE attempt_id = ?", (attempt_id,),
        ).fetchone()


def test_view_reads_the_legacy_default_key(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    run_id = store.add_online(_record(), session_id="s1")
    attempt_id = f"{run_id}:a1"
    with store._connect() as connection:
        connection.execute(
            "DELETE FROM experiment_measurements WHERE attempt_id = ?",
            (attempt_id,),
        )
    _insert_measurement(store, attempt_id, "default", 0.2, 0.1)
    row = _view_row(store, attempt_id)
    assert row["baseline_time_ms"] == pytest.approx(0.2)
    assert row["kernel_time_ms"] == pytest.approx(0.1)


def test_view_prefers_the_canonical_key_when_both_exist(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    run_id = store.add_online(_record(), session_id="s1")
    attempt_id = f"{run_id}:a1"
    with store._connect() as connection:
        connection.execute(
            "DELETE FROM experiment_measurements WHERE attempt_id = ?",
            (attempt_id,),
        )
    _insert_measurement(store, attempt_id, "default", 0.9, 0.8)
    _insert_measurement(store, attempt_id, "aggregate-unspecified", 0.2, 0.1)
    row = _view_row(store, attempt_id)
    assert row["baseline_time_ms"] == pytest.approx(0.2)
    assert row["kernel_time_ms"] == pytest.approx(0.1)


def test_view_ignores_per_case_measurements(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    run_id = store.add_online(_record(), session_id="s1")
    attempt_id = f"{run_id}:a1"
    with store._connect() as connection:
        connection.execute(
            "DELETE FROM experiment_measurements WHERE attempt_id = ?",
            (attempt_id,),
        )
    _insert_measurement(store, attempt_id, "case-0", 0.9, 0.8)
    row = _view_row(store, attempt_id)
    assert row["baseline_time_ms"] is None
    assert row["kernel_time_ms"] is None


def test_retrieval_finds_a_legacy_default_measurement(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    signature = OperatorSignature(
        "matmul", dtypes=("float16",), shapes=((64, 64),),
    )
    run_id = store.add_online(_record(signature=signature), session_id="s1")
    attempt_id = f"{run_id}:a1"
    with store._connect() as connection:
        connection.execute(
            "DELETE FROM experiment_measurements WHERE attempt_id = ?",
            (attempt_id,),
        )
        connection.execute(
            "UPDATE experiment_runs SET provenance = 'agent' WHERE id = ?",
            (run_id,),
        )
    _insert_measurement(store, attempt_id, "default", 0.2, 0.1)
    hits = store.search_measured_implementations(
        signature, "musa", "triton", direction="forward",
    )
    assert [hit.id for hit in hits] == [attempt_id]