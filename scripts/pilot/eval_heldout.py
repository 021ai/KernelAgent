"""M2.5-F2: eval_heldout — MUSA holdout evaluation via the M1.3 gate.

The evaluation reuses the M1.3 gate components (``MusaVerifier`` on real
hardware; a spy/stub verifier on CPU) instead of building a bespoke evaluator.
Each holdout sample is judged exactly once per model pass; the comparison
baseline is the untrained base model (0-shot) on the same holdout set.

◎ Real-hardware item: ``MusaVerifier.verify`` runs the MUSA worker and needs a
true MUSA device.  On CPU a spy verifier is injected; the field ``gate_name``
records which gate instance produced the report so the audit trail is honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

SCHEMA_VERSION = "pilot_eval_v1"


class _Gate(Protocol):
    """Structural type of an M1.3 gate component (verifier)."""

    def verify(self, kernel_code: Any, problem_file: Any, test_code: Any) -> bool:
        ...


@dataclass(frozen=True)
class HoldoutCase:
    """One MUSA-holdout evaluation case."""

    sample_id: str
    family: str
    kernel_code: str
    problem_file: str = ""
    test_code: tuple[str, ...] = ()
    #: Optional measured speedup of the reference kernel (for distribution).
    reference_speedup: float = 0.0

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "family": self.family,
            "kernel_code": self.kernel_code,
            "problem_file": self.problem_file,
            "test_code": list(self.test_code),
            "reference_speedup": self.reference_speedup,
        }


@dataclass(frozen=True)
class EvalReport:
    """Result of one evaluation pass over the holdout set."""

    n_samples: int
    corr: float  # correctness pass rate of this pass
    gate_name: str
    label: str  # e.g. "before" (0-shot base) / "after" (trained)
    per_family: dict[str, dict[str, float]] = field(default_factory=dict)
    speedup_distribution: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "n_samples": self.n_samples,
            "corr": self.corr,
            "gate_name": self.gate_name,
            "label": self.label,
            "per_family": self.per_family,
            "speedup_distribution": self.speedup_distribution,
        }


def _gate_name(gate: Any) -> str:
    cls = type(gate)
    return f"{cls.__module__}.{cls.__name__}"


def eval_heldout(
    model_dir: str,
    holdout: list[HoldoutCase],
    *,
    gate: _Gate,
    label: str = "after",
    generate: Callable[[str, HoldoutCase], str] | None = None,
) -> EvalReport:
    """Evaluate a model on the MUSA holdout set through the M1.3 gate.

    ``generate(model_dir, case) -> kernel_code`` produces the model's candidate
    for a case; when omitted the case's own ``kernel_code`` is used (dry-run /
    stub path).  Each case is verified exactly once — corr is the fraction of
    cases for which ``gate.verify`` returns True.  ``speedup_distribution``
    summarises the reference speedups (min/median/max) for context.
    """

    if generate is None:
        generate = lambda _model, case: case.kernel_code  # noqa: E731

    passed = 0
    per_family_pass: dict[str, int] = {}
    per_family_total: dict[str, int] = {}
    speedups: list[float] = []

    for case in holdout:
        candidate = generate(model_dir, case)
        ok = bool(gate.verify(candidate, case.problem_file, list(case.test_code)))
        passed += 1 if ok else 0
        per_family_total[case.family] = per_family_total.get(case.family, 0) + 1
        if ok:
            per_family_pass[case.family] = per_family_pass.get(case.family, 0) + 1
        if case.reference_speedup > 0:
            speedups.append(case.reference_speedup)

    n = len(holdout)
    corr = (passed / n) if n else 0.0
    per_family = {
        fam: {
            "n": float(per_family_total[fam]),
            "corr": per_family_pass.get(fam, 0) / per_family_total[fam],
        }
        for fam in sorted(per_family_total)
    }
    speedup_distribution: dict[str, float] = {}
    if speedups:
        ordered = sorted(speedups)
        mid = len(ordered) // 2
        median = (
            ordered[mid]
            if len(ordered) % 2
            else (ordered[mid - 1] + ordered[mid]) / 2
        )
        speedup_distribution = {
            "min": ordered[0],
            "median": median,
            "max": ordered[-1],
            "count": float(len(ordered)),
        }

    return EvalReport(
        n_samples=n,
        corr=corr,
        gate_name=_gate_name(gate),
        label=label,
        per_family=per_family,
        speedup_distribution=speedup_distribution,
    )
