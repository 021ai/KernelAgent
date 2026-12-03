"""A10: a missing reflection must not erase the measured verdict.

Before the fix every attempt whose reflection failed was stored with
``claim_type='unclassified'`` and ``predicate='unknown'``, so all evidence rows
came back ``inconclusive`` even when the benchmark had a clear answer.  The
claim is now reconstructed from ``comparison.status``.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from triton_kernel_agent.experience import OperatorSignature, SQLiteExperienceStore
from triton_kernel_agent.experience.experiment_db import run_report
from triton_kernel_agent.measurement_policy import interleaved_pair
from triton_kernel_agent.opt_manager import OptimizationManager, _claims_from_comparison


def _manager(tmp_path):
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.experience_store = SQLiteExperienceStore(tmp_path / "memory.sqlite3")
    manager._active_experience_signature = OperatorSignature(
        "elementwise", dtypes=("float32",), shapes=((128,),),
        interface={"inputs": [
            {"shape": [128], "dtype": "torch.float32", "stride": [1]},
        ]},
    )
    manager._active_experience_direction = "forward"
    manager.worker_kwargs = {
        "target_platform": "musa", "kernel_backend": "musa", "layout": "contiguous",
    }
    manager.logger = SimpleNamespace(warning=lambda *args: None)
    manager.openai_model = "test-model"
    return manager


def _paired(candidate_ms):
    """Build a real interleaved AB/BA schedule so the verdict is noise-aware."""
    parent, candidate = interleaved_pair(
        lambda role: {"samples_ms": [1.0 if role == "parent" else candidate_ms] * 3},
        "parent", "candidate",
    )
    return parent, candidate


def _record(manager, *, candidate_ms, reflexion):
    parent, candidate = _paired(candidate_ms)
    manager._record_experiences([{
        "attempt_kernel_code": "measured candidate",
        "attempt": {
            "passed_verification": True,
            "is_improvement": candidate["comparison"]["adopt"],
            "time_before_ms": 1.0,
            "time_after_ms": candidate_ms,
            "evidence_baseline_ms": 1.0,
            "baseline_samples_ms": parent["samples_ms"],
            "kernel_samples_ms": candidate["samples_ms"],
            "comparison": candidate["comparison"],
        },
        "reflexion": reflexion,
    }])
    store = manager.experience_store
    with store._connect() as connection:
        run_id = connection.execute("SELECT id FROM experiment_runs").fetchone()[0]
        return run_report(connection, run_id)["attempts"][0]


def test_faster_verdict_without_reflection_becomes_a_recommendation(tmp_path):
    attempt = _record(_manager(tmp_path), candidate_ms=0.5, reflexion={})
    claims = {row["claim_type"]: row for row in attempt["claims"]}
    assert "performance_recommendation" in claims
    assert claims["performance_recommendation"]["predicate"] == "candidate_improves_parent"
    assert claims["performance_recommendation"]["relation"] == "supports"
    assert "unclassified" not in claims


def test_slower_verdict_without_reflection_becomes_a_warning(tmp_path):
    attempt = _record(_manager(tmp_path), candidate_ms=2.0, reflexion={})
    claims = {row["claim_type"]: row for row in attempt["claims"]}
    assert "performance_warning" in claims
    assert claims["performance_warning"]["predicate"] == "candidate_does_not_improve_parent"
    assert claims["performance_warning"]["relation"] == "supports"
    assert "unclassified" not in claims


def test_inconclusive_verdict_without_reflection_stays_unresolved(tmp_path):
    # Equal timings give no verdict, so the warning is recorded but cannot be
    # supported: ``claim_relation`` must not promote a tie into evidence.
    attempt = _record(_manager(tmp_path), candidate_ms=1.0, reflexion={})
    claims = {row["claim_type"]: row for row in attempt["claims"]}
    assert "performance_warning" in claims
    assert claims["performance_warning"]["relation"] == "inconclusive"


def test_model_claims_win_over_the_derived_fallback(tmp_path):
    attempt = _record(_manager(tmp_path), candidate_ms=0.5, reflexion={"claims": [{
        "text": "The tested launch change does not improve this workload",
        "claim_type": "performance_warning",
        "conditions": {},
    }]})
    kinds = {row["claim_type"] for row in attempt["claims"]}
    assert "performance_warning" in kinds
    assert "performance_recommendation" not in kinds


def test_unverified_attempt_gets_no_derived_claim(tmp_path):
    manager = _manager(tmp_path)
    manager._record_experiences([{
        "attempt_kernel_code": "broken candidate",
        "attempt": {
            "passed_verification": False,
            "is_improvement": False,
            "time_before_ms": 1.0,
            "comparison": {"status": "faster", "adopt": True},
            "error_message": "output mismatch",
        },
        "reflexion": {},
    }])
    store = manager.experience_store
    with store._connect() as connection:
        run_id = connection.execute("SELECT id FROM experiment_runs").fetchone()[0]
        attempt = run_report(connection, run_id)["attempts"][0]
    assert all(row["claim_type"] != "performance_recommendation"
               for row in attempt["claims"])


@pytest.mark.parametrize("status,expected", [
    ("faster", "performance_recommendation"),
    ("slower", "performance_warning"),
    ("inconclusive", "performance_warning"),
    ("", None),
    ("unknown", None),
])
def test_derivation_table(status, expected):
    claims = _claims_from_comparison({"status": status})
    assert [claim["claim_type"] for claim in claims] == ([expected] if expected else [])


def test_derived_claims_survive_normalization():
    from triton_kernel_agent.experience.evidence import normalize_claims
    for status in ("faster", "slower", "inconclusive"):
        derived = _claims_from_comparison({"status": status})
        assert normalize_claims(derived) == derived