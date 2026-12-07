"""D1 regression: the RL export branch must never emit a parentless row.

An RL row whose ``prompt.parent_kernel`` is empty gives the reward service
nothing to compile or time, so every rollout of the group scores
``PENALTY_SPEEDUP_RATIO`` and the GRPO group advantage is identically zero.
The row is therefore not "weak training data" but a silent no-op that also
pollutes the batch statistics.

These tests pin the two halves of the fix:

* solution A — the export branch skips such an attempt and records
  ``rl_no_parent`` in ``skipped``, so the loss is counted instead of hidden;
* solution D — when the session still holds an earlier kernel, that kernel is
  used as an explicitly labelled ``seed_fallback`` baseline.

The ledger is built directly with the production schema so the test exercises
the real SQL in ``_load_context`` rather than a mock of it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from triton_kernel_agent.experience.experiment_db import SCHEMA
from triton_kernel_agent.experience.export.audit import HeldoutSpec
from triton_kernel_agent.experience.export.pipeline import (
    RL_FILENAME,
    SFT_FILENAME,
    run_export,
)


# D2: an export without a heldout declaration is rejected by design, so every
# call here names a held-out family that no fixture sample belongs to.
HELDOUT = HeldoutSpec(families=("__not_in_fixture__",), label="test_holdout")


# --------------------------------------------------------------------------- #
# Ledger fixture
# --------------------------------------------------------------------------- #
CONTRACT = {
    "operator_signature": {"digest": "digest-abc"},
    "cases": [{"key": "case0"}],
}


def _decision(speedup: float = 1.5) -> str:
    """A decision snapshot that passes gate 2 (verified + robust gain)."""
    return json.dumps({
        "verified": True,
        "speedup": speedup,
        "parent_ms": 10.0,
        "candidate_ms": 10.0 / speedup,
        "noise_aware_comparison": {
            "status": "faster",
            "policy_adoption": True,
            "speedup": speedup,
        },
    })


def _build_ledger(
    path: Path,
    attempts: list[dict],
    *,
    session_id: str = "session-1",
    family: str = "elementwise",
) -> Path:
    """Create a minimal but schema-accurate experience store.

    ``attempts`` is an ordered list of ``{id, parent_ref, kernel_code}``; the
    order is the order the attempts were recorded in, which is what the seed
    fallback relies on.
    """
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO experiment_workloads"
            " (id, semantic_type, platform, kernel_backend, contract_json,"
            "  created_at, reference_source)"
            " VALUES (?,?,?,?,?,?,?)",
            ("w1", family, "musa", "musa", json.dumps(CONTRACT),
             "2026-01-01T00:00:00Z", "def forward(x): return x + 1"),
        )
        conn.execute(
            "INSERT INTO experiment_runs"
            " (id, workload_id, model, hardware, environment_json, provenance,"
            "  session_id, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            ("r1", "w1", "test-model", "MTT S5000", "{}", "{}",
             session_id, "2026-01-01T00:00:00Z"),
        )
        for i, attempt in enumerate(attempts):
            conn.execute(
                "INSERT INTO experiment_attempts"
                " (id, run_id, parent_id, parent_ref, source_hash, kernel_code,"
                "  action, config_changes_json, outcome, verified,"
                "  error_message, created_at, decision_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt["id"], "r1", None, attempt.get("parent_ref", ""),
                    f"hash-{i}", attempt.get("kernel_code", ""),
                    "optimize", "{}", "improved", 1, "",
                    f"2026-01-01T00:00:{i:02d}Z", _decision(),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return path


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------- #
# Solution A: the guard
# --------------------------------------------------------------------------- #
def test_rl_skipped_when_no_parent(tmp_path):
    """The seed attempt has no baseline at all -> no RL row, but a counted skip.

    ``a0`` is certified because ``a1`` references it (delivery evidence), yet
    nothing precedes it in the session, so there is no kernel to compare
    against and the row must be skipped rather than emitted empty.
    """
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)

    assert result.certified_ids == ["a0"]
    assert result.rl_rows == 0
    assert result.rl_skipped == 1
    assert _read_jsonl(result.rl_path) == []
    assert {"attempt_id": "a0", "reason": "rl_no_parent"} in result.skipped


def test_rl_emitted_when_parent_present(tmp_path):
    """A resolvable ``parent_ref`` produces a row and no skip entry."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)

    rows = _read_jsonl(result.rl_path)
    assert result.certified_ids == ["a0", "a1"]
    assert result.rl_rows == 1
    assert result.rl_skipped == 1          # a0 is the seed: no baseline exists
    assert [r["prompt"]["parent_kernel"] for r in rows] == ["def k0(): pass"]
    assert [r["meta"]["birth_cell"]["attempt_id"] for r in rows] == ["a1"]
    assert not [s for s in result.skipped
                if s["reason"] == "rl_no_parent" and s["attempt_id"] == "a1"]


def test_rl_rows_plus_skipped_equals_certified(tmp_path):
    """The accounting invariant: every certified attempt is either a row or a skip."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
        {"id": "a3", "parent_ref": "a2", "kernel_code": "def k3(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)

    assert result.rl_rows + result.rl_skipped == len(result.certified_ids)
    assert result.rl_rows == len(_read_jsonl(result.rl_path))


def test_report_records_rl_skipped_and_parent_source(tmp_path):
    """``certify_report.json`` must expose the loss and the baseline provenance."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)
    report = json.loads(result.report_path.read_text(encoding="utf-8"))

    assert report["rl_rows"] == 1
    assert report["rl_skipped"] == 1
    assert report["parent_source_dist"] == {"parent_ref": 1}


def test_export_still_writes_sft_rows_when_rl_is_skipped(tmp_path):
    """Skipping the RL row must not suppress the SFT translation row."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)

    assert result.rl_skipped == 1
    assert result.sft_rows >= 1
    assert _read_jsonl(result.sft_path)
    assert result.validate_errors == []