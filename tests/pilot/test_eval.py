"""M2.5-T2: test_eval_uses_m13_gate_components — spy verifier + per-sample corr."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pilot.eval_heldout import HoldoutCase, eval_heldout
from scripts.pilot.verdict import (
    VERDICT_MARGINAL,
    VERDICT_NO_GO,
    VERDICT_PASS,
    render_verdict,
)


class SpyMusaVerifier:
    """CPU stand-in for the M1.3 MusaVerifier (◎ real device复核).

    Named to echo the real gate so ``gate_name`` in the report identifies the
    M1.3 component family; records every verify call to assert per-sample corr.
    """

    def __init__(self, pass_ids: set[str] | None = None):
        self.pass_ids = pass_ids or set()
        self.calls: list[str] = []

    def verify(self, kernel_code, problem_file, test_code) -> bool:
        # kernel_code carries the sample_id in the dry-run path (see generate).
        self.calls.append(str(kernel_code))
        return str(kernel_code) in self.pass_ids


def _holdout() -> list[HoldoutCase]:
    return [
        HoldoutCase("h1", "matmul", "k_h1", reference_speedup=1.2),
        HoldoutCase("h2", "matmul", "k_h2", reference_speedup=0.9),
        HoldoutCase("h3", "attention", "k_h3", reference_speedup=1.5),
        HoldoutCase("h4", "reduction", "k_h4", reference_speedup=1.1),
    ]


def _generate(_model: str, case: HoldoutCase) -> str:
    # Dry-run generation: emit the sample_id as the candidate so the spy can
    # decide pass/fail deterministically per sample.
    return case.sample_id


def test_eval_uses_m13_gate_components():
    spy = SpyMusaVerifier(pass_ids={"h1", "h3"})
    report = eval_heldout("model_dir", _holdout(), gate=spy, label="after", generate=_generate)

    # corr counted exactly once per sample: 4 calls, 2 passes.
    assert len(spy.calls) == 4
    assert sorted(spy.calls) == ["h1", "h2", "h3", "h4"]
    assert report.n_samples == 4
    assert abs(report.corr - 0.5) < 1e-9
    # gate identifies the M1.3 component (spy echoing MusaVerifier).
    assert "MusaVerifier" in report.gate_name
    # per-family breakdown complete.
    assert report.per_family["matmul"]["corr"] == 0.5
    assert report.per_family["attention"]["corr"] == 1.0
    assert report.per_family["reduction"]["corr"] == 0.0
    # speedup distribution fields complete.
    sd = report.speedup_distribution
    assert sd["count"] == 4.0
    assert sd["min"] == 0.9 and sd["max"] == 1.5
    assert abs(sd["median"] - (1.1 + 1.2) / 2) < 1e-9


def test_eval_before_after_structure():
    holdout = _holdout()
    before = eval_heldout(
        "base", holdout, gate=SpyMusaVerifier(pass_ids={"h1"}), label="before", generate=_generate
    )
    after = eval_heldout(
        "trained", holdout, gate=SpyMusaVerifier(pass_ids={"h1", "h2", "h3"}),
        label="after", generate=_generate,
    )
    assert before.label == "before" and after.label == "after"
    assert before.corr == 0.25 and after.corr == 0.75


def _report(corr: float, n: int, label: str, per_family=None):
    from scripts.pilot.eval_heldout import EvalReport

    return EvalReport(
        n_samples=n, corr=corr, gate_name="spy", label=label, per_family=per_family or {}
    )


def test_verdict_pass_on_significant_positive():
    fam_b = {"matmul": {"corr": 0.2}, "attention": {"corr": 0.3}}
    fam_a = {"matmul": {"corr": 0.7}, "attention": {"corr": 0.8}}
    before = _report(0.25, 400, "before", fam_b)
    after = _report(0.75, 400, "after", fam_a)
    v = render_verdict(before, after, alpha=0.05, signal_threshold=0.0)
    assert v.verdict == VERDICT_PASS
    assert v.delta_corr == 0.5
    assert v.p_value < 0.05
    assert v.consistent_families is True
    assert v.stat_method
    assert abs(v.per_family["matmul"]["delta"] - 0.5) < 1e-9


def test_verdict_marginal_on_positive_not_significant():
    before = _report(0.50, 20, "before")
    after = _report(0.60, 20, "after")
    v = render_verdict(before, after, alpha=0.05, signal_threshold=0.0)
    assert v.verdict == VERDICT_MARGINAL
    assert v.delta_corr > 0
    assert v.p_value >= 0.05


def test_verdict_no_go_on_zero_or_negative_delta():
    before = _report(0.50, 200, "before")
    after = _report(0.50, 200, "after")
    v = render_verdict(before, after, alpha=0.05, signal_threshold=0.0)
    assert v.verdict == VERDICT_NO_GO
    assert v.delta_corr == 0.0

    after_neg = _report(0.40, 200, "after")
    v2 = render_verdict(before, after_neg, alpha=0.05, signal_threshold=0.0)
    assert v2.verdict == VERDICT_NO_GO
    assert v2.delta_corr < 0
