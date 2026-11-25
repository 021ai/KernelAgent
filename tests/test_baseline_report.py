"""M1.5-T1 (design unit tests 3 & 4): baseline report rendering + binding.

A BaselineReport with failing combinations renders corr/fast_p/median
speedup/sample-count columns plus negative-result classification counts;
JSON+MD dual artifacts are produced and the JSON is re-consumable.  Every
cell carries a binding (contract digest or problem hash); an empty binding
refuses publication.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_baseline_suite import (  # noqa: E402
    ERR_GENERATION,
    ERR_VERIFY,
    aggregate_baseline,
    make_cell,
    run_baseline_suite,
)

PROBLEMS = [
    {"id": "mm1", "family": "matmul", "source": "def mm(): ..."},
    {"id": "red1", "family": "reduction", "source": "def red(): ..."},
    {"id": "ew1", "family": "elementwise", "source": "def ew(): ..."},
]


def _stub_runner(problem, platform, seeds, rounds):
    # musa/mm1 has 3 verify_failed + 1 generation_error (negative results).
    errs = {}
    if problem["id"] == "mm1" and platform == "musa":
        errs = {ERR_VERIFY: 3, ERR_GENERATION: 1}
    return make_cell(
        problem, platform,
        candidates=seeds * rounds, verified=24,
        speedups=[1.1, 1.3, 0.9, 1.2], wall_seconds=5.0,
        contract_digest="digest-abc123",
        error_counts=errs,
    )


class TestAggregateRendersGateTableAndNegativeCounts:
    def test_table_columns_and_negative_counts(self, tmp_path):
        report = run_baseline_suite(
            PROBLEMS, ("cuda", "musa"), seeds=4, rounds=10,
            created_at="2026-11-22T00:00:00Z",
            environment_snapshot={"registry": "v1", "host": "node0"},
            runner=_stub_runner,
        )
        out = aggregate_baseline(report, tmp_path / "baseline_M-A.md")
        text = out.read_text(encoding="utf-8")
        # Header carries the gate columns.
        for col in ("corr", "fast_p", "中位加速比", "样本数",
                    "gen_err", "verify_fail", "bench_err"):
            assert col in text
        # Negative-result counts for musa/mm1 appear in the table.
        musa_mm1 = [l for l in text.splitlines()
                    if l.startswith("| musa | matmul | mm1 |")][0]
        assert "| 1 | 3 | 0 |" in musa_mm1  # gen_err=1, verify=3, bench=0
        # environment_snapshot is embedded.
        assert "registry" in text and "node0" in text

    def test_json_sidecar_reconsumable(self, tmp_path):
        report = run_baseline_suite(
            PROBLEMS, ("cuda", "musa"), seeds=4, rounds=10,
            created_at="2026-11-22T00:00:00Z",
            environment_snapshot={"registry": "v1"},
            runner=_stub_runner,
        )
        out = aggregate_baseline(report, tmp_path / "baseline_M-A.md")
        sidecar = Path(str(out) + ".json")
        assert sidecar.exists()
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert data["schema_version"] == "baseline_suite_v1"
        assert len(data["cells"]) == 6  # 3 problems x 2 platforms
        # Idempotent: re-render produces identical bytes.
        first = out.read_bytes()
        aggregate_baseline(report, tmp_path / "baseline_M-A.md")
        assert out.read_bytes() == first


class TestBaselineBindingToContractDigest:
    def test_contract_digest_binding(self):
        cell = make_cell(
            PROBLEMS[0], "musa", candidates=40, verified=24,
            speedups=[1.1], wall_seconds=1.0, contract_digest="d-123",
        )
        assert cell.binding_kind == "contract_digest"
        assert cell.binding_value == "d-123"

    def test_problem_hash_fallback_binding(self):
        cell = make_cell(
            PROBLEMS[0], "musa", candidates=40, verified=24,
            speedups=[1.1], wall_seconds=1.0, contract_digest="",
        )
        assert cell.binding_kind == "problem_hash"
        assert cell.binding_value  # sha256[:24] of the source

    def test_empty_binding_refuses_publication(self):
        def bad_runner(problem, platform, seeds, rounds):
            cell = make_cell(
                problem, platform, candidates=40, verified=24,
                speedups=[1.1], wall_seconds=1.0, contract_digest="d",
            )
            # Force an empty binding to prove the gate trips.
            object.__setattr__(cell, "binding_kind", "")
            return cell

        with pytest.raises(ValueError, match="binding_kind"):
            run_baseline_suite(
                PROBLEMS[:1], ("musa",), seeds=4, rounds=10,
                runner=bad_runner,
            )
