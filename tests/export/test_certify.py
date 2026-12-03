"""Unit test 1: gate-2 three conditions + mere-retrieval rejection."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.experiment_db import initialize
from triton_kernel_agent.experience.export.certify import (
    DELIVERY_BEST_KERNEL,
    DELIVERY_PARENT_REF,
    certify_rate_report,
    certify_samples,
)
from triton_kernel_agent.experience.export.models import (
    REASON_GAIN_NOT_ROBUST,
    REASON_MERE_RETRIEVAL,
    REASON_NO_DELIVERY,
    REASON_VERIFIED_MISSING,
)

ROBUST = json.dumps({
    "noise_aware_comparison": {"status": "faster", "policy_adoption": True},
})
NOT_ROBUST = json.dumps({
    "noise_aware_comparison": {"status": "equal", "policy_adoption": False},
})
CONTRACT = json.dumps({"operator_signature": {"digest": "sig-digest-1"}})


def _make_db(db: Path) -> None:
    conn = sqlite3.connect(str(db))
    initialize(conn)
    conn.close()


def _seed(db: Path) -> None:
    """Five attempt classes (a)-(e) from the module-7 test spec."""
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO experiment_workloads (id, semantic_type, platform,"
        " kernel_backend, contract_json, created_at)"
        " VALUES ('w1','matmul','musa','triton',?, '2026-01-01')",
        (CONTRACT,),
    )
    conn.execute(
        "INSERT INTO experiment_runs VALUES ('r1','w1','m','hw','{}','', 's1','2026-01-01')")
    attempts = [
        # (a) verified + robust + referenced by a later attempt -> certified.
        ("a_ref", "r1", "", "k", 1, ROBUST),
        ("a_later", "r1", "a_ref", "k2", 1, ROBUST),  # parent_ref -> a_ref
        # (b) verified + robust + best-kernel landing event -> certified.
        ("a_best", "r1", "", "k", 1, ROBUST),
        # (c) verified + robust but only retrieved -> mere_retrieval.
        ("a_mere", "r1", "", "k", 1, ROBUST),
        # (d) verified but gain not robust -> gain_not_robust.
        ("a_equal", "r1", "", "k", 1, NOT_ROBUST),
        # (e) not verified -> verified_missing.
        ("a_unv", "r1", "", "k", 0, ROBUST),
    ]
    conn.executemany(
        "INSERT INTO experiment_attempts"
        " (id, run_id, parent_id, parent_ref, source_hash, kernel_code, action,"
        "  config_changes_json, outcome, verified, error_message, created_at,"
        "  decision_json)"
        " VALUES (?, ?, NULL, ?, 'h', ?, 'act', '{}', 'ok', ?, '', '2026-01-02', ?)",
        attempts,
    )
    # (b) is the session's best kernel: its measured kernel_ms == best_time_ms.
    conn.execute(
        "INSERT INTO experiment_measurements"
        " (id, attempt_id, case_key, inputs_json, baseline_ms, kernel_ms,"
        "  samples_json, verified, benchmark_json, created_at)"
        " VALUES ('m1','a_best','c1','[]', 2.0, 1.0, '[]', 1, '{}', '2026-01-02')")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS experience_retrieval_events ("
        " id TEXT PRIMARY KEY, session_id TEXT, stage TEXT, signature_json TEXT,"
        " case_ids_json TEXT, seed_ids_json TEXT, outcome_json TEXT,"
        " created_at TEXT, direction TEXT, selection_json TEXT)")
    # (b) best-kernel landing: stage=optimization with success=True.
    conn.execute(
        "INSERT INTO experience_retrieval_events"
        " (id, session_id, stage, signature_json, case_ids_json, seed_ids_json,"
        "  outcome_json, created_at, direction, selection_json)"
        " VALUES ('e1','s1','optimization','{}','[]','[]',?, '2026-01-03','','{}')",
        (json.dumps({"success": True, "best_time_ms": 1.0}),),
    )
    # (c) mere retrieval: a generation event referencing a_mere, no adoption.
    conn.execute(
        "INSERT INTO experience_retrieval_events"
        " (id, session_id, stage, signature_json, case_ids_json, seed_ids_json,"
        "  outcome_json, created_at, direction, selection_json)"
        " VALUES ('e2','s1','generation','{}','[\"a_mere\"]','[]','{}',"
        " '2026-01-03','','{}')",
    )
    conn.commit()
    conn.close()


def test_gate2_three_conditions_and_mere_retrieval_rejected(tmp_path):
    db = tmp_path / "exp.db"
    _make_db(db)
    _seed(db)

    certified, rejected = certify_samples(db, platform="musa")
    by_id = {c.attempt_id: c for c in certified}
    reasons = {r.attempt_id: r.rejection_reason for r in rejected}

    # (a) certified via parent_ref; (b) certified via best-kernel landing.
    assert by_id["a_ref"].delivery_evidence == DELIVERY_PARENT_REF
    assert by_id["a_best"].delivery_evidence == DELIVERY_BEST_KERNEL
    # birth_cell five fields present on a certified sample.
    cell = by_id["a_ref"].birth_cell
    assert cell.operator_signature_digest == "sig-digest-1"
    assert cell.family == "matmul" and cell.platform == "musa"
    assert cell.run_id == "r1" and cell.attempt_id == "a_ref"
    # (c) mere retrieval; (d) gain not robust; (e) verified missing.
    assert reasons["a_mere"] == REASON_MERE_RETRIEVAL
    assert reasons["a_equal"] == REASON_GAIN_NOT_ROBUST
    assert reasons["a_unv"] == REASON_VERIFIED_MISSING
    # a_later is verified+robust but has no delivery evidence of its own.
    assert reasons["a_later"] == REASON_NO_DELIVERY
    # Conservation: nothing dropped.
    assert len(certified) + len(rejected) == 6


def test_certify_rate_report_buckets(tmp_path):
    db = tmp_path / "exp.db"
    _make_db(db)
    _seed(db)
    certified, rejected = certify_samples(db, platform="musa")
    report = certify_rate_report(certified, rejected)
    assert report["total_attempts"] == 6
    assert report["certified"] == 2
    assert report["rejection_reasons"][REASON_MERE_RETRIEVAL] == 1
    assert report["rejection_reasons"][REASON_NO_DELIVERY] == 1
    assert report["certified_by_platform"] == {"musa": 2}
    assert report["certified_by_family"] == {"matmul": 2}


def test_platform_filter_excludes_other_platforms(tmp_path):
    db = tmp_path / "exp.db"
    _make_db(db)
    _seed(db)
    certified, rejected = certify_samples(db, platform="cuda")
    assert certified == [] and rejected == []
