"""M2.5-F3 (verdict half): render_verdict — the M-B Go/No-Go report.

The verdict report is the written embodiment of the M-B hard gate.  It compares
the 0-shot base (``eval_before``) with the trained model (``eval_after``) on the
same MUSA holdout set and emits one of three states:

- ``PASS``     — Δcorr statistically significant and positive, consistent across families;
- ``MARGINAL`` — positive but not significant (half-scale rerun / shrink scope);
- ``NO-GO``    — Δ≈0 or negative (report honestly, shrink to in-system reuse).

Significance uses a two-proportion z-test on the corr rates (chi-square
equivalent for a 2x2 table); small samples are reported as MARGINAL rather than
forced into PASS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

SCHEMA_VERSION = "pilot_verdict_v1"

VERDICT_PASS = "PASS"
VERDICT_MARGINAL = "MARGINAL"
VERDICT_NO_GO = "NO-GO"

STAT_METHOD = "two-proportion z-test (chi-square equivalent)"


@dataclass(frozen=True)
class VerdictReport:
    """The M-B gate verdict."""

    verdict: str  # PASS | MARGINAL | NO-GO
    stat_method: str
    delta_corr: float
    p_value: float
    alpha: float
    signal_threshold: float
    n_before: int
    n_after: int
    corr_before: float
    corr_after: float
    per_family: dict[str, dict[str, float]] = field(default_factory=dict)
    consistent_families: bool = False

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict,
            "stat_method": self.stat_method,
            "delta_corr": self.delta_corr,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "signal_threshold": self.signal_threshold,
            "n_before": self.n_before,
            "n_after": self.n_after,
            "corr_before": self.corr_before,
            "corr_after": self.corr_after,
            "per_family": self.per_family,
            "consistent_families": self.consistent_families,
        }


def _two_proportion_z(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """Return (z, two-sided p-value) for H0: p1 == p2 (p2 - p1 the effect)."""

    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    # two-sided p via the normal survival function (erfc, no scipy needed)
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return z, p_value


def _family_consistency(before: dict, after: dict) -> tuple[dict, bool]:
    """Per-family Δcorr and whether the trend is consistent (non-negative)."""

    per_family: dict[str, dict[str, float]] = {}
    families = set(before) | set(after)
    non_negative = 0
    counted = 0
    for fam in sorted(families):
        b = before.get(fam, {}).get("corr", 0.0)
        a = after.get(fam, {}).get("corr", 0.0)
        per_family[fam] = {"corr_before": b, "corr_after": a, "delta": a - b}
        if fam in after:
            counted += 1
            if a - b >= 0:
                non_negative += 1
    consistent = counted > 0 and non_negative == counted
    return per_family, consistent


def render_verdict(
    eval_before,
    eval_after,
    *,
    alpha: float = 0.05,
    signal_threshold: float = 0.0,
) -> VerdictReport:
    """Render the M-B verdict from two holdout EvalReports.

    ``signal_threshold`` is the minimum Δcorr treated as a real effect (below it
    the result is NO-GO even if the sign is positive).  A positive Δ that clears
    the threshold but fails the significance test is MARGINAL.
    """

    p1, n1 = eval_before.corr, eval_before.n_samples
    p2, n2 = eval_after.corr, eval_after.n_samples
    delta = p2 - p1
    _z, p_value = _two_proportion_z(p1, n1, p2, n2)
    per_family, consistent = _family_consistency(
        eval_before.per_family, eval_after.per_family
    )

    if delta <= signal_threshold:
        verdict = VERDICT_NO_GO
    elif p_value < alpha and consistent:
        verdict = VERDICT_PASS
    else:
        verdict = VERDICT_MARGINAL

    return VerdictReport(
        verdict=verdict,
        stat_method=STAT_METHOD,
        delta_corr=delta,
        p_value=p_value,
        alpha=alpha,
        signal_threshold=signal_threshold,
        n_before=n1,
        n_after=n2,
        corr_before=p1,
        corr_after=p2,
        per_family=per_family,
        consistent_families=consistent,
    )
