"""D1 regression: the seed fallback that reconstructs a lost baseline.

``parent_ref`` is empty for half of the ledger because the lineage map key
collapses to ``r1_w0`` (``opt_manager.py:1087``).  The parent program *was*
measured — ``decision.parent_ms`` is positive for every affected attempt — but
its id was never recorded, so it cannot be resolved from the ledger.

Solution D reconstructs the closest still-addressable program: the first
kernel of the same session and family.  The fallback is deliberately narrow:

* it never returns the attempt itself (a kernel is not its own baseline, and
  ``speedup_ratio_vs_parent`` would be identically 1.0);
* it never returns a later attempt (a descendant is not a baseline);
* it never overrides a real ``parent_ref``;
* it is always labelled ``seed_fallback`` so downstream can down-weight it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from triton_kernel_agent.experience.experiment_db import SCHEMA
from triton_kernel_agent.experience.export.audit import HeldoutSpec
from triton_kernel_agent.experience.export.pipeline import (
    _load_context,
    _parent_kernel,
    _seed_kernel,
    _session_index,
    run_export,
)


# D2: an export without a heldout declaration is rejected by design, so every
# call here names a held-out family that no fixture sample belongs to.
HELDOUT = HeldoutSpec(families=("__not_in_fixture__",), label="test_holdout")


CONTRACT = {"operator_signature": {"digest": "digest-abc"}}


def _decision(speedup: float = 1.5) -> str:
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


def _context(path: Path) -> dict:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return _load_context(conn)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# _load_context: the session id must be loaded, otherwise no fallback is possible
# --------------------------------------------------------------------------- #
def test_load_context_carries_session_and_family(tmp_path):
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
    ])
    entry = _context(db)["a0"]

    assert entry["session_id"] == "session-1"
    assert entry["family"] == "elementwise"


# --------------------------------------------------------------------------- #
# _seed_kernel
# --------------------------------------------------------------------------- #
def test_seed_fallback_resolves_session_seed(tmp_path):
    """An attempt with no ``parent_ref`` falls back to the session's first kernel."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "", "kernel_code": "def k2(): pass"},
    ])
    context = _context(db)
    index = _session_index(context)

    assert _parent_kernel(context, context["a2"]) == ""
    assert _seed_kernel(context, context["a2"], index, "a2") == "def k0(): pass"


def test_seed_fallback_never_returns_the_attempt_itself(tmp_path):
    """The seed attempt has no earlier kernel, so it must not be its own baseline."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "", "kernel_code": "def k1(): pass"},
    ])
    context = _context(db)
    index = _session_index(context)

    assert _seed_kernel(context, context["a0"], index, "a0") == ""


def test_seed_fallback_never_returns_a_later_attempt(tmp_path):
    """A descendant is not a baseline: only attempts recorded earlier qualify."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": ""},
        {"id": "a1", "parent_ref": "", "kernel_code": "def k1(): pass"},
    ])
    context = _context(db)
    index = _session_index(context)

    # a0 is first and has no kernel; a1 comes later and must not be borrowed.
    assert _seed_kernel(context, context["a0"], index, "a0") == ""


def test_seed_fallback_empty_when_session_has_no_kernel(tmp_path):
    """No usable kernel anywhere in the session -> the row is still skipped."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": ""},
        {"id": "a1", "parent_ref": "a0", "kernel_code": ""},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)

    assert result.certified_ids == ["a0"]
    assert result.rl_rows == 0
    assert result.rl_skipped == len(result.certified_ids)
    assert result.parent_source_dist == {}


def test_parent_ref_takes_precedence_over_seed(tmp_path):
    """A real lineage edge is never replaced by the session seed."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
        {"id": "a3", "parent_ref": "a2", "kernel_code": "def k3(): pass"},
    ])
    context = _context(db)
    index = _session_index(context)

    assert _parent_kernel(context, context["a2"]) == "def k1(): pass"
    assert _seed_kernel(context, context["a2"], index, "a2") == "def k0(): pass"

    result = run_export(db, tmp_path / "out", heldout=HELDOUT)
    rows = {
        json.loads(line)["meta"]["birth_cell"]["attempt_id"]: json.loads(line)
        for line in result.rl_path.read_text(encoding="utf-8").splitlines() if line
    }
    assert rows["a2"]["prompt"]["parent_kernel"] == "def k1(): pass"
    assert rows["a2"]["meta"]["parent_source"] == "parent_ref"
    assert rows["a2"]["reward_spec"]["baseline"] == "parent"


def test_seed_fallback_is_labelled_in_the_row(tmp_path):
    """A fallback baseline must be distinguishable from a real lineage edge."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
        {"id": "a3", "parent_ref": "a2", "kernel_code": "def k3(): pass"},
        {"id": "a4", "parent_ref": "", "kernel_code": "def k4(): pass"},
        {"id": "a5", "parent_ref": "a4", "kernel_code": "def k5(): pass"},
    ])
    result = run_export(db, tmp_path / "out", heldout=HELDOUT)
    rows = {
        json.loads(line)["meta"]["birth_cell"]["attempt_id"]: json.loads(line)
        for line in result.rl_path.read_text(encoding="utf-8").splitlines() if line
    }

    # a4 lost its lineage edge, so it borrows the session seed (a0).
    assert rows["a4"]["prompt"]["parent_kernel"] == "def k0(): pass"
    assert rows["a4"]["meta"]["parent_source"] == "seed_fallback"
    assert rows["a4"]["reward_spec"]["baseline"] == "seed"
    # a1 and a2 kept theirs and must not be relabelled.
    assert rows["a1"]["meta"]["parent_source"] == "parent_ref"
    assert rows["a2"]["meta"]["parent_source"] == "parent_ref"
    assert result.parent_source_dist == {"parent_ref": 2, "seed_fallback": 1}


def test_seed_fallback_is_scoped_to_the_family(tmp_path):
    """A different operator family in the same session is not a valid baseline."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
    ])
    # Re-point the workload at another family: the seed must no longer match.
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "UPDATE experiment_workloads SET semantic_type = 'reduction'"
        )
        conn.commit()
    finally:
        conn.close()

    context = _context(db)
    index = _session_index(context)
    assert _seed_kernel(context, context["a0"], index, "a0") == ""