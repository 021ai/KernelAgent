"""E0 P-2: seed ledger fixture (种子台账).

Builds a deterministic experience DB covering the five attempt classes from
the module-7 gate-2 spec, across 2 runs x 2 platforms (cuda/musa) x 2
operator families (matmul/reduction), plus one holdout-collision sample for
the leakage self-test.

Attempt classes (per the E0 plan §3 P-2):
  (a) verified + robust + referenced by a later attempt  -> certified (parent_ref)
  (b) verified + robust + best-kernel landing event      -> certified (best_kernel)
  (c) verified + robust but only retrieved               -> mere_retrieval
  (d) verified but gain not robust                       -> gain_not_robust
  (e) not verified                                       -> verified_missing
  (x) verified + robust, no delivery of its own          -> no_delivery (the "later" attempt)

The ledger is built with plain SQL (same pattern as tests/export/test_certify.py)
so the fixture is independent of the generation pipeline under test.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from triton_kernel_agent.experience.experiment_db import initialize

ROBUST = json.dumps({
    "noise_aware_comparison": {"status": "faster", "policy_adoption": True},
    "speedup": 1.25,
    "verified": True,
})
NOT_ROBUST = json.dumps({
    "noise_aware_comparison": {"status": "equal", "policy_adoption": False},
    "verified": True,
})

#: Two operator families x two platforms; each workload carries a distinct
#: signature digest so digest-level leakage checks have real keys to bite on.
WORKLOADS = {
    # workload_id: (family, platform, signature_digest)
    "w_matmul_musa": ("matmul", "musa", "sig-matmul-musa-001"),
    "w_matmul_cuda": ("matmul", "cuda", "sig-matmul-cuda-001"),
    "w_reduction_musa": ("reduction", "musa", "sig-reduction-musa-001"),
    "w_reduction_cuda": ("reduction", "cuda", "sig-reduction-cuda-001"),
}

#: The holdout set (M-B MUSA holdout): one family + one digest.  The seed
#: ledger deliberately contains one train sample sharing the holdout digest
#: (see HOLDOUT_LEAK_WORKLOAD) so check_leakage's synthetic-injection self-test
#: has a real collision partner; split_train_holdout's negative control uses it.
HOLDOUT_DIGEST = "sig-holdout-musa-999"
HOLDOUT_FAMILY = "holdout_family"

#: A train-side workload whose digest collides with the holdout digest — the
#: "holdout 同 digest 样本" required by the E0 plan P-2.
LEAK_WORKLOAD = ("w_leak", "matmul", "musa", HOLDOUT_DIGEST)


def _contract_json(digest: str) -> str:
    return json.dumps({"operator_signature": {"digest": digest}})


def build_seed_ledger(db_path: Path) -> dict[str, object]:
    """Create the seed ledger at ``db_path``; return a summary dict.

    The summary carries the attempt-id maps the E0 driver asserts against
    (certified ids, rejection-reason map, counts).
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    initialize(conn)

    # --- workloads + runs -------------------------------------------------
    for wid, (family, platform, digest) in WORKLOADS.items():
        conn.execute(
            "INSERT INTO experiment_workloads (id, semantic_type, platform,"
            " kernel_backend, contract_json, created_at)"
            " VALUES (?, ?, ?, 'triton', ?, '2026-01-01')",
            (wid, family, platform, _contract_json(digest)),
        )
    # leak workload (train sample sharing the holdout digest)
    lw_id, lw_family, lw_platform, lw_digest = LEAK_WORKLOAD
    conn.execute(
        "INSERT INTO experiment_workloads (id, semantic_type, platform,"
        " kernel_backend, contract_json, created_at)"
        " VALUES (?, ?, ?, 'triton', ?, '2026-01-01')",
        (lw_id, lw_family, lw_platform, _contract_json(lw_digest)),
    )

    runs = {
        # run_id: (workload_id, session_id)
        "r_matmul_musa": ("w_matmul_musa", "sess-mm-musa"),
        "r_matmul_cuda": ("w_matmul_cuda", "sess-mm-cuda"),
        "r_reduction_musa": ("w_reduction_musa", "sess-rd-musa"),
        "r_reduction_cuda": ("w_reduction_cuda", "sess-rd-cuda"),
        "r_leak": ("w_leak", "sess-leak"),
    }
    for rid, (wid, sid) in runs.items():
        conn.execute(
            "INSERT INTO experiment_runs VALUES (?, ?, 'model-x', 'hw-stub', '{}',"
            " 'seed', ?, '2026-01-01')",
            (rid, wid, sid),
        )

    # --- attempts: the five gate-2 classes on the musa matmul run ---------
    # (full matrix on r_matmul_musa; other runs get a minimal certified pair
    #  so per-platform/per-family buckets are non-empty.)
    def _ins_attempt(attempt_id, run_id, parent_ref, verified, decision, created="2026-01-02"):
        conn.execute(
            "INSERT INTO experiment_attempts"
            " (id, run_id, parent_id, parent_ref, source_hash, kernel_code, action,"
            "  config_changes_json, outcome, verified, error_message, created_at,"
            "  decision_json)"
            " VALUES (?, ?, NULL, ?, 'h', ?, 'act', '{}', 'ok', ?, '', ?, ?)",
            (attempt_id, run_id, parent_ref,
             f"# kernel {attempt_id}", verified, created, decision),
        )

    # r_matmul_musa: full five-class matrix
    _ins_attempt("a_ref", "r_matmul_musa", "", 1, ROBUST)
    _ins_attempt("a_later", "r_matmul_musa", "a_ref", 1, ROBUST)   # parent_ref -> a_ref
    _ins_attempt("a_best", "r_matmul_musa", "", 1, ROBUST)
    _ins_attempt("a_mere", "r_matmul_musa", "", 1, ROBUST)
    _ins_attempt("a_equal", "r_matmul_musa", "", 1, NOT_ROBUST)
    _ins_attempt("a_unv", "r_matmul_musa", "", 0, ROBUST)

    # other runs: one certified (parent_ref pattern) + one referencing attempt
    for rid, prefix in (
        ("r_matmul_cuda", "c"),
        ("r_reduction_musa", "rm"),
        ("r_reduction_cuda", "rc"),
    ):
        _ins_attempt(f"{prefix}_src", rid, "", 1, ROBUST)
        _ins_attempt(f"{prefix}_consumer", rid, f"{prefix}_src", 1, ROBUST)

    # leak run: one certified sample carrying the holdout digest
    _ins_attempt("leak_src", "r_leak", "", 1, ROBUST)
    _ins_attempt("leak_consumer", "r_leak", "leak_src", 1, ROBUST)

    # --- measurements: a_best is the session best (kernel_ms == best_time) --
    conn.execute(
        "INSERT INTO experiment_measurements"
        " (id, attempt_id, case_key, inputs_json, baseline_ms, kernel_ms,"
        "  samples_json, verified, benchmark_json, created_at)"
        " VALUES ('m_best','a_best','c1','[]', 2.0, 1.0, '[]', 1, '{}', '2026-01-02')")

    # --- retrieval events ---------------------------------------------------
    conn.execute(
        "CREATE TABLE IF NOT EXISTS experience_retrieval_events ("
        " id TEXT PRIMARY KEY, session_id TEXT, stage TEXT, signature_json TEXT,"
        " case_ids_json TEXT, seed_ids_json TEXT, outcome_json TEXT,"
        " created_at TEXT, direction TEXT, selection_json TEXT)")
    # (b) best-kernel landing: stage=optimization, success=True, best_time_ms=1.0
    conn.execute(
        "INSERT INTO experience_retrieval_events"
        " (id, session_id, stage, signature_json, case_ids_json, seed_ids_json,"
        "  outcome_json, created_at, direction, selection_json)"
        " VALUES ('e_best','sess-mm-musa','optimization','{}','[]','[]',?,"
        " '2026-01-03','','{}')",
        (json.dumps({"success": True, "best_time_ms": 1.0}),),
    )
    # (c) mere retrieval: generation event referencing a_mere, no adoption
    conn.execute(
        "INSERT INTO experience_retrieval_events"
        " (id, session_id, stage, signature_json, case_ids_json, seed_ids_json,"
        "  outcome_json, created_at, direction, selection_json)"
        " VALUES ('e_mere','sess-mm-musa','generation','{}','[\"a_mere\"]','[]',"
        " '{}', '2026-01-03','','{}')")

    conn.commit()

    # --- summary ------------------------------------------------------------
    summary = {
        "db_path": str(db_path),
        "workloads": {k: v for k, v in WORKLOADS.items()},
        "holdout": {"digests": [HOLDOUT_DIGEST], "families": [HOLDOUT_FAMILY]},
        "expected": {
            "certified_ids": [
                "a_ref", "a_best",
                "c_src", "rm_src", "rc_src", "leak_src",
            ],
            "rejection_reasons": {
                "a_mere": "mere_retrieval",
                "a_equal": "gain_not_robust",
                "a_unv": "verified_missing",
                "a_later": "no_delivery",
                "c_consumer": "no_delivery",
                "rm_consumer": "no_delivery",
                "rc_consumer": "no_delivery",
                "leak_consumer": "no_delivery",
            },
        },
    }
    conn.close()
    return summary
