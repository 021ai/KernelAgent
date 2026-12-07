"""D2 regression: the export CLIs must refuse an empty heldout declaration.

Solution B closes the hole at the entry point.  ``run_export`` now records
``heldout_not_declared`` and ``ExportResult.ok`` returns ``False``, but a
caller that ignores the verdict would still ship unaudited data.  The CLIs
therefore fail fast:

* ``kernelagent-export`` (``scripts/e2e/export_training_data.py``) exits with
  argparse's usage error unless ``--allow-empty-heldout`` is passed;
* ``run_b5_scale.py`` raises ``SystemExit`` before it touches the store.

Solution C is covered too: the B5 acceptance table gained a
``heldout declared`` row, and the offline verifier now FAILs (instead of
warning) on an empty declaration.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from triton_kernel_agent.experience.experiment_db import SCHEMA
from triton_kernel_agent.experience.export.audit import HeldoutSpec


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORT_CLI = PROJECT_ROOT / "scripts" / "e2e" / "export_training_data.py"


def _load_module(path: Path, name: str):
    """Import a script by path so the test does not depend on packaging."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CONTRACT = {
    "operator_signature": {"digest": "digest-abc"},
    "cases": [{"key": "case0"}],
}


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


def _build_ledger(path: Path) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO experiment_workloads"
            " (id, semantic_type, platform, kernel_backend, contract_json,"
            "  created_at, reference_source)"
            " VALUES (?,?,?,?,?,?,?)",
            ("w1", "elementwise", "musa", "musa", json.dumps(CONTRACT),
             "2026-01-01T00:00:00Z", "def forward(x): return x + 1"),
        )
        conn.execute(
            "INSERT INTO experiment_runs"
            " (id, workload_id, model, hardware, environment_json, provenance,"
            "  session_id, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            ("r1", "w1", "test-model", "MTT S5000", "{}", "{}",
             "session-1", "2026-01-01T00:00:00Z"),
        )
        for i, (aid, parent, code) in enumerate([
            ("a0", "", "def k0(): pass"),
            ("a1", "a0", "def k1(): pass"),
        ]):
            conn.execute(
                "INSERT INTO experiment_attempts"
                " (id, run_id, parent_id, parent_ref, source_hash, kernel_code,"
                "  action, config_changes_json, outcome, verified,"
                "  error_message, created_at, decision_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, "r1", None, parent, f"hash-{i}", code, "optimize", "{}",
                 "improved", 1, "", f"2026-01-01T00:00:{i:02d}Z", _decision()),
            )
        conn.commit()
    finally:
        conn.close()
    return path


# --------------------------------------------------------------------------- #
# Solution B: kernelagent-export CLI
# --------------------------------------------------------------------------- #
def test_export_cli_rejects_empty_heldout(tmp_path):
    """No declaration and no opt-out -> argparse usage error (exit 2)."""
    module = _load_module(EXPORT_CLI, "_d2_export_cli_reject")
    db = _build_ledger(tmp_path / "exp.sqlite3")

    with pytest.raises(SystemExit) as excinfo:
        module.main(["--db", str(db), "--out", str(tmp_path / "out")])

    assert excinfo.value.code == 2


def test_export_cli_accepts_explicit_empty_heldout(tmp_path):
    """``--allow-empty-heldout`` is the documented escape hatch."""
    module = _load_module(EXPORT_CLI, "_d2_export_cli_allow")
    db = _build_ledger(tmp_path / "exp.sqlite3")

    code = module.main([
        "--db", str(db), "--out", str(tmp_path / "out"),
        "--allow-empty-heldout",
    ])

    # The run is still rejected (ok is False) but it did execute.
    assert code == 1
    report = json.loads(
        (tmp_path / "out" / "certify_report.json").read_text(encoding="utf-8")
    )
    assert report["heldout_declared"] is False
    assert report["ok"] is False


def test_export_cli_accepts_declared_heldout(tmp_path):
    """A declared held-out family makes the run acceptable."""
    module = _load_module(EXPORT_CLI, "_d2_export_cli_declared")
    db = _build_ledger(tmp_path / "exp.sqlite3")

    code = module.main([
        "--db", str(db), "--out", str(tmp_path / "out"),
        "--heldout-families", "__not_in_fixture__",
    ])

    assert code == 0
    report = json.loads(
        (tmp_path / "out" / "certify_report.json").read_text(encoding="utf-8")
    )
    assert report["heldout_declared"] is True
    assert report["heldout"]["families"] == ["__not_in_fixture__"]
    assert report["ok"] is True


def test_export_cli_parses_comma_separated_heldout(tmp_path):
    """Both keys accept comma-separated lists and are trimmed."""
    module = _load_module(EXPORT_CLI, "_d2_export_cli_csv")
    db = _build_ledger(tmp_path / "exp.sqlite3")

    code = module.main([
        "--db", str(db), "--out", str(tmp_path / "out"),
        "--heldout-families", " conv , softmax ",
        "--heldout-digests", "sig-a,sig-b",
        "--heldout-label", "musa_holdout_v1",
    ])

    assert code == 0
    report = json.loads(
        (tmp_path / "out" / "certify_report.json").read_text(encoding="utf-8")
    )
    assert report["heldout"]["families"] == ["conv", "softmax"]
    assert report["heldout"]["digests"] == ["sig-a", "sig-b"]
    assert report["heldout"]["label"] == "musa_holdout_v1"


# --------------------------------------------------------------------------- #
# Solution B: run_b5_scale.py guard
# --------------------------------------------------------------------------- #
def test_b5_scale_has_heldout_cli_flags():
    """The B5 driver must expose the same declaration surface as the CLI."""
    path = (
        PROJECT_ROOT.parent / "test_units_e2e" / "scripts" / "e2e"
        / "run_b5_scale.py"
    )
    if not path.exists():
        pytest.skip("test_units_e2e is not present next to the package")
    source = path.read_text(encoding="utf-8")

    for flag in (
        "--heldout-digests",
        "--heldout-families",
        "--heldout-label",
        "--allow-empty-heldout",
    ):
        assert flag in source, f"{flag} missing from run_b5_scale.py"


def test_b5_scale_acceptance_has_heldout_check():
    """Solution C: the acceptance table must gate on the declaration itself."""
    path = (
        PROJECT_ROOT.parent / "test_units_e2e" / "scripts" / "e2e"
        / "run_b5_scale.py"
    )
    if not path.exists():
        pytest.skip("test_units_e2e is not present next to the package")
    source = path.read_text(encoding="utf-8")

    assert '"heldout declared"' in source
    assert "heldout_declared" in source


# --------------------------------------------------------------------------- #
# Solution C: offline verifier severity
# --------------------------------------------------------------------------- #
def test_verify_export_data_fails_on_empty_heldout():
    """The verifier must FAIL, not warn — a warning is easy to scroll past."""
    path = (
        PROJECT_ROOT.parent / "test_units_e2e" / "scripts" / "e2e"
        / "verify_export_data.py"
    )
    if not path.exists():
        pytest.skip("test_units_e2e is not present next to the package")
    source = path.read_text(encoding="utf-8")

    marker = "L0-14 heldout 声明"
    assert marker in source
    # The empty-declaration branch must call rep.fail, not rep.warn.  The
    # marker sits inside the call, so look at the 200 chars before it.
    index = source.index(marker)
    branch = source[max(0, index - 200):index]
    assert "rep.fail(" in branch
    assert "rep.warn(" not in branch


# --------------------------------------------------------------------------- #
# HeldoutSpec contract used by both CLIs
# --------------------------------------------------------------------------- #
def test_cli_split_semantics_match_heldout_spec():
    """The CLIs strip before building the spec, so blanks never count."""
    # ``declared`` is a plain truthiness test on the tuples; the CLIs are what
    # guarantee no blank token reaches it.
    assert HeldoutSpec().declared is False
    assert HeldoutSpec(digests=(), families=()).declared is False
    # A blank-only CLI value parses to an empty tuple, i.e. not declared.
    assert tuple(
        part.strip() for part in " , ,".split(",") if part.strip()
    ) == ()