"""Unit test 5 (DoD main): TG_op excludes self-reuse; cohort disclaimer."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.dedup_layering.transfer_metrics import (
    COHORT_DISCLAIMER,
    CohortSpec,
    compute_transfer_metrics,
)

from .conftest import certified_decision, make_connection, seed_bundle


def _attempt(local_id, *, parent_ref="", adopted=True, verified=True):
    decision = certified_decision() if adopted else {}
    return {
        "id": local_id,
        "kernel_code": f"k-{local_id}",
        "action": "gen",
        "outcome": "success",
        "verified": verified,
        "parent_ref": parent_ref,
        "decision": decision,
    }


def test_tg_excludes_self_reuse():
    conn = make_connection()
    # Three certified source entries across two families/platforms.
    seed_bundle(conn, run_id="run-mm", family="matmul", platform="musa",
                digest="d-mm", attempts=[_attempt("src")])
    seed_bundle(conn, run_id="run-sm", family="softmax", platform="musa",
                digest="d-sm", attempts=[_attempt("src")])
    # Cross-platform certified entry (same family on cuda → TG_platform).
    seed_bundle(conn, run_id="run-mm-cuda", family="matmul", platform="cuda",
                digest="d-mm-cuda", attempts=[_attempt("src")])

    # Five adoptions: 2 self-reuse (same family+digest), 3 cross-operator.
    seed_bundle(conn, run_id="run-c1", family="matmul", platform="musa",
                digest="d-mm",
                attempts=[_attempt("c1", parent_ref="run-mm:src")])   # self
    seed_bundle(conn, run_id="run-c2", family="matmul", platform="musa",
                digest="d-mm",
                attempts=[_attempt("c2", parent_ref="run-mm:src")])   # self
    seed_bundle(conn, run_id="run-c3", family="layernorm", platform="musa",
                digest="d-ln",
                attempts=[_attempt("c3", parent_ref="run-mm:src")])   # cross
    seed_bundle(conn, run_id="run-c4", family="softmax", platform="musa",
                digest="d-sm2",
                attempts=[_attempt("c4", parent_ref="run-mm:src")])   # cross
    seed_bundle(conn, run_id="run-c5", family="matmul", platform="musa",
                digest="d-mm9",
                attempts=[_attempt("c5", parent_ref="run-sm:src")])   # cross

    metrics = compute_transfer_metrics(conn)
    assert metrics.certified_entries == 3
    assert metrics.adopted_entries == 2  # run-mm:src, run-sm:src
    assert metrics.self_reuse_adoptions == 2
    assert metrics.cross_operator_adoptions == 3
    # TG_op denominator excludes self-reuse: 3 cross / 3 = 1.0.
    assert abs(metrics.tg_op - 1.0) < 1e-9
    # Entry landing rate: 2 adopted sources / 3 certified.
    assert abs(metrics.entry_landing_rate - 2 / 3) < 1e-9
    # TG_platform: matmul appears verified on musa+cuda → both matmul
    # certified entries count as migrated (2 of 3).
    assert metrics.migrated_entries == 2
    assert abs(metrics.tg_platform - 2 / 3) < 1e-9
    # Cohort honest disclaimer (FK rule 8).
    assert metrics.cohort.disclaimer == COHORT_DISCLAIMER
    assert "provenance cohort" in metrics.cohort.disclaimer
    # Adoption distribution matrix: source family × recipient family@platform.
    assert metrics.adoption_distribution["matmul"]["layernorm@musa"] == 1
    assert metrics.adoption_distribution["matmul"]["softmax@musa"] == 1
    assert metrics.adoption_distribution["softmax"]["matmul@musa"] == 1

    # Control arm: switch off → self-reuse stays in the denominator and the
    # rate drops measurably (the inflation the guard prevents).
    control = compute_transfer_metrics(conn, exclude_self_reuse=False)
    assert control.self_reuse_adoptions == 2
    assert control.cross_operator_adoptions == 3
    assert abs(control.tg_op - 3 / 5) < 1e-9  # self-reuse counted in total
    # The difference between arms is exactly the self-reuse share.
    assert metrics.tg_op > control.tg_op

    # Cohort scoping: platform filter narrows the ledger.
    cuda_only = compute_transfer_metrics(conn, cohort=CohortSpec(
        label="cuda-only", platform="cuda"))
    assert cuda_only.certified_entries == 1
    assert cuda_only.cohort.label == "cuda-only"
