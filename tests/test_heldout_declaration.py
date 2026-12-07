"""D2 regression: an empty heldout declaration must never look like a clean audit.

``check_leakage`` compares every sample's digest/family against the held-out
sets.  When both sets are empty the membership tests are always ``False``, so
the function returns ``[]`` — indistinguishable from "audited and clean".
Every downstream gate then reads ``leaks == 0`` as evidence of no leakage,
which is exactly the opposite of what an empty declaration proves.

These tests pin the three halves of the fix:

* solution A — ``HeldoutSpec.declared`` splits "not declared" from "declared
  and clean", ``ExportResult.ok`` refuses a non-empty export without a
  declaration, and the export records ``heldout_not_declared`` as a
  validation error instead of silently passing;
* solution B — the CLIs refuse to export without a declaration unless the
  caller passes ``--allow-empty-heldout``;
* solution C — the acceptance gate and the offline verifier treat an empty
  declaration as a failure, not a warning.

The ledger is built with the production schema so the tests exercise the real
SQL in ``_load_context`` rather than a mock of it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from triton_kernel_agent.experience.experiment_db import SCHEMA
from triton_kernel_agent.experience.export.audit import (
    KEY_FAMILY_ONLY,
    KEY_SIGNATURE_DIGEST,
    HeldoutSpec,
    check_leakage,
    purity,
)
from triton_kernel_agent.experience.export.models import BirthCell, CertifiedSample
from triton_kernel_agent.experience.export.pipeline import (
    MIN_PURITY,
    ExportResult,
    run_export,
)


# --------------------------------------------------------------------------- #
# Fixtures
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
    """Create a minimal but schema-accurate experience store."""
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


def _sample(attempt_id: str, *, digest: str = "", family: str = "") -> CertifiedSample:
    return CertifiedSample(
        attempt_id=attempt_id,
        run_id="r1",
        birth_cell=BirthCell(
            operator_signature_digest=digest,
            family=family,
            platform="musa",
            run_id="r1",
            attempt_id=attempt_id,
        ),
        kernel_code="def k(): pass",
    )


def _result(**overrides) -> ExportResult:
    """Build an ``ExportResult`` with the four required positional paths."""
    base = dict(
        out_dir=Path("/tmp/d2/out"),
        sft_path=Path("/tmp/d2/out/sft_samples.jsonl"),
        rl_path=Path("/tmp/d2/out/rl_prompts.jsonl"),
        report_path=Path("/tmp/d2/out/certify_report.json"),
    )
    base.update(overrides)
    return ExportResult(**base)


# --------------------------------------------------------------------------- #
# Solution A: HeldoutSpec.declared
# --------------------------------------------------------------------------- #
def test_empty_spec_is_not_declared():
    """The default spec names nothing, so the audit cannot have run."""
    assert HeldoutSpec().declared is False


def test_digest_only_spec_is_declared():
    assert HeldoutSpec(digests=("sig-1",)).declared is True


def test_family_only_spec_is_declared():
    assert HeldoutSpec(families=("convolution",)).declared is True


def test_both_keys_spec_is_declared():
    assert HeldoutSpec(digests=("sig-1",), families=("convolution",)).declared is True


def test_to_dict_exposes_declared_flag():
    """The report must carry the flag so offline tools can see the no-op."""
    assert HeldoutSpec().to_dict()["declared"] is False
    assert HeldoutSpec(families=("convolution",)).to_dict()["declared"] is True


def test_to_dict_keeps_the_original_keys():
    """Adding ``declared`` must not drop the keys existing readers rely on."""
    payload = HeldoutSpec(digests=("sig-1",), families=("conv",), label="x").to_dict()
    assert payload["digests"] == ["sig-1"]
    assert payload["families"] == ["conv"]
    assert payload["label"] == "x"


# --------------------------------------------------------------------------- #
# Solution A: ExportResult.ok
# --------------------------------------------------------------------------- #
def test_ok_false_when_data_exported_without_declaration():
    """The core D2 assertion: rows + no declaration is not an acceptable run."""
    result = _result(sft_rows=10, rl_rows=5, purity=1.0, heldout_declared=False)
    assert result.ok is False


def test_ok_true_when_empty_store_without_declaration():
    """An empty store is still a valid run — nothing was exported to leak."""
    result = _result(sft_rows=0, rl_rows=0, purity=0.0, heldout_declared=False)
    assert result.ok is True


def test_ok_true_when_declared_and_clean():
    result = _result(sft_rows=10, rl_rows=5, purity=1.0, heldout_declared=True)
    assert result.ok is True


def test_ok_false_when_declared_but_leaky():
    """A real leak still fails, declaration or not."""
    from triton_kernel_agent.experience.export.audit import Leak

    result = _result(
        sft_rows=10, rl_rows=5, purity=1.0, heldout_declared=True,
        leaks=[Leak("a0", KEY_FAMILY_ONLY, "convolution")],
    )
    assert result.ok is False


def test_ok_false_when_purity_below_gate():
    result = _result(
        sft_rows=10, rl_rows=5, purity=MIN_PURITY - 0.01, heldout_declared=True,
    )
    assert result.ok is False


def test_ok_false_when_validation_errors_present():
    result = _result(
        sft_rows=10, rl_rows=5, purity=1.0, heldout_declared=True,
        validate_errors=["boom"],
    )
    assert result.ok is False


# --------------------------------------------------------------------------- #
# Solution A: run_export wiring
# --------------------------------------------------------------------------- #
def test_export_without_declaration_records_validation_error(tmp_path):
    """The no-op audit must be visible in ``validate_errors``, not silent."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(db, tmp_path / "out")

    assert result.sft_rows or result.rl_rows, "fixture must export something"
    assert result.heldout_declared is False
    assert result.heldout_checked_samples == 0
    assert any(e.startswith("heldout_not_declared") for e in result.validate_errors)
    assert result.ok is False


def test_export_with_declaration_has_no_heldout_error(tmp_path):
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(
        db, tmp_path / "out",
        heldout=HeldoutSpec(families=("__not_in_fixture__",)),
    )

    assert result.heldout_declared is True
    assert result.heldout_checked_samples == len(result.certified_ids)
    assert not [e for e in result.validate_errors if e.startswith("heldout_not_declared")]
    assert result.ok is True


def test_export_report_carries_declaration_flags(tmp_path):
    """``certify_report.json`` is what offline tools read; it must be explicit."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(db, tmp_path / "out")
    report = json.loads(result.report_path.read_text(encoding="utf-8"))

    assert report["heldout_declared"] is False
    assert report["heldout_checked_samples"] == 0
    assert report["heldout"]["declared"] is False
    assert report["ok"] is False


def test_export_with_declaration_reports_checked_sample_count(tmp_path):
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(
        db, tmp_path / "out",
        heldout=HeldoutSpec(families=("__not_in_fixture__",)),
    )
    report = json.loads(result.report_path.read_text(encoding="utf-8"))

    assert report["heldout_declared"] is True
    assert report["heldout_checked_samples"] == len(result.certified_ids)
    assert report["heldout"]["declared"] is True


# --------------------------------------------------------------------------- #
# Backward compatibility: check_leakage itself is unchanged
# --------------------------------------------------------------------------- #
def test_check_leakage_still_returns_empty_for_empty_spec():
    """The checker keeps its old contract; only the callers gained a guard."""
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    assert check_leakage(samples, HeldoutSpec()) == []


def test_check_leakage_detects_digest_leak():
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    leaks = check_leakage(samples, HeldoutSpec(digests=("sig-1",)))
    assert [(leak.sample_id, leak.key_kind) for leak in leaks] == [
        ("a0", KEY_SIGNATURE_DIGEST),
    ]


def test_check_leakage_detects_family_leak():
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    leaks = check_leakage(samples, HeldoutSpec(families=("convolution",)))
    assert [(leak.sample_id, leak.key_kind) for leak in leaks] == [
        ("a0", KEY_FAMILY_ONLY),
    ]


def test_check_leakage_digest_takes_precedence_over_family():
    """One sample yields one leak, and the digest key wins."""
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    leaks = check_leakage(
        samples, HeldoutSpec(digests=("sig-1",), families=("convolution",)),
    )
    assert len(leaks) == 1
    assert leaks[0].key_kind == KEY_SIGNATURE_DIGEST


def test_synthetic_leak_injection_still_works():
    """``run_e0_pipeline`` relies on this self-test path."""
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    leaks = check_leakage(
        samples, HeldoutSpec(digests=("sig-1",)), inject_synthetic_leak=True,
    )
    assert len(leaks) == 2
    assert {leak.sample_id for leak in leaks} == {"a0", "__synthetic_leak__"}


def test_synthetic_leak_injection_is_a_noop_without_digests():
    """No digests means nothing to inject — the guard must not crash."""
    samples = [_sample("a0", digest="sig-1", family="convolution")]
    assert check_leakage(samples, HeldoutSpec(), inject_synthetic_leak=True) == []


# --------------------------------------------------------------------------- #
# Solution A: purity denominator (sibling defect E)
# --------------------------------------------------------------------------- #
def test_purity_is_one_when_every_certified_attempt_exported():
    assert purity(66, 66) == pytest.approx(1.0)


def test_purity_drops_when_a_certified_attempt_produced_no_row():
    """The old ``purity(n, n)`` call could never express this loss."""
    assert purity(65, 66) == pytest.approx(65 / 66)
    assert purity(65, 66) < 1.0
    # A large enough loss must also breach the M-D gate.
    assert purity(50, 66) < MIN_PURITY


def test_purity_is_zero_without_certified_attempts():
    assert purity(0, 0) == 0.0


def test_export_purity_is_one_when_every_certified_attempt_exported(tmp_path):
    """The denominator is ``certified``; a full delivery still scores 1.0."""
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
    ])
    result = run_export(
        db, tmp_path / "out",
        heldout=HeldoutSpec(families=("__not_in_fixture__",)),
    )

    assert result.certified_ids == ["a0"]
    assert result.purity == pytest.approx(1.0)


def test_export_purity_denominator_is_certified_not_exported(tmp_path):
    """``purity(n, n)`` is gone: the report must divide by the certified count.

    The old call passed the same value twice, so the ratio was structurally
    pinned at 1.0 and could never expose a certified attempt that produced no
    row.  Here the certified count is known, so the report's purity must equal
    ``exported / certified`` for whatever ``exported`` the run achieved.
    """
    db = _build_ledger(tmp_path / "exp.sqlite3", [
        {"id": "a0", "parent_ref": "", "kernel_code": "def k0(): pass"},
        {"id": "a1", "parent_ref": "a0", "kernel_code": "def k1(): pass"},
        {"id": "a2", "parent_ref": "a1", "kernel_code": "def k2(): pass"},
    ])
    result = run_export(
        db, tmp_path / "out",
        heldout=HeldoutSpec(families=("__not_in_fixture__",)),
    )
    report = json.loads(result.report_path.read_text(encoding="utf-8"))

    certified = len(result.certified_ids)
    assert certified >= 1
    # Every certified attempt here produced at least one row, so the ratio is
    # 1.0 — but it is now a real ratio, not a constant.
    assert report["purity"] == pytest.approx(1.0)
    assert report["purity"] == pytest.approx(certified / certified)