"""A13: the production export pipeline must reach the real store.

Before this patch the renderers (``render_sft_translation`` /
``render_sft_improvement`` / ``render_rl_prompt`` / ``validate_output_files``)
were only called from ``tests/format/*`` and ``scripts/e2e/run_e0_pipeline.py``
— no production path turned a real experience store into training data, and
``pyproject.toml`` had no export console script.

These tests drive ``run_export()`` and the CLI against a real SQLite store
built through ``SQLiteExperienceStore`` (the same path the agent uses), so a
regression in the ledger schema or in the gate-2 chain shows up here.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from triton_kernel_agent.experience import (
    ExperienceRecord,
    SQLiteExperienceStore,
    build_operator_signature,
)
from triton_kernel_agent.experience.export.audit import HeldoutSpec
from triton_kernel_agent.experience.export.pipeline import (
    MIN_PURITY,
    REPORT_FILENAME,
    RL_FILENAME,
    SFT_FILENAME,
    run_export,
)
from triton_kernel_agent.measurement_policy import BLOCKS, WINDOWS

REFERENCE = "import torch\n\ndef matmul(a, b):\n    return a @ b\n"
PARENT_KERNEL = "import triton\n# parent kernel\n"
CANDIDATE_KERNEL = "import triton\n# candidate kernel\n"


def _schedule() -> list[dict[str, object]]:
    """A valid interleaved AB/BA schedule (what ``compare()`` demands)."""
    return [
        {"block": block, "role": role}
        for block in range(BLOCKS)
        for role in (("parent", "candidate") if block % 2 == 0
                     else ("candidate", "parent"))
    ]


def _seed(
    db_path: Path,
    *,
    attempt_id: str = "a1",
    platform: str = "musa",
    verified: bool = True,
    faster: bool = True,
    parent_ref: str = "",
    reference_source: str = REFERENCE,
) -> str:
    """One attempt in the real ledger; returns ``run_id:attempt_id``.

    ``faster=True`` produces a gate-2 clean sample (verified + robust gain +
    delivery evidence); ``faster=False`` produces a rejected one.
    """
    count = BLOCKS * WINDOWS
    parent_ms, candidate_ms = (1.0, 0.7) if faster else (1.0, 1.0)
    store = SQLiteExperienceStore(db_path)
    # A real signature, not a hand-built one: the digest is what the birth
    # cell, the leakage audit and the RL ``contract_digest`` all read, and an
    # empty digest makes every operator look identical.
    signature = build_operator_signature(REFERENCE)
    record = ExperienceRecord(
        id=attempt_id,
        signature=signature,
        platform=platform,
        kernel_backend="triton",
        direction="forward",
        outcome="improved" if faster else "unchanged",
        verified=verified,
        kernel_code=CANDIDATE_KERNEL,
        baseline_time_ms=parent_ms,
        kernel_time_ms=candidate_ms,
        baseline_samples_ms=(parent_ms,) * count,
        kernel_samples_ms=(candidate_ms,) * count,
        comparison={
            "adopt": faster,
            "reason": "robust_practical_gain" if faster else "no_gain",
            "measurement_schedule": _schedule(),
        },
        hardware="test-gpu",
        reference_source=reference_source,
        parent_ref=parent_ref,
    )
    run_id = store.add_online(record, session_id="s1")
    event_id = store.log_retrieval(
        session_id="s1", stage="optimization", signature=signature,
        records=[], seeds=[],
    )
    store.set_retrieval_outcome(
        event_id, {"success": True, "best_time_ms": candidate_ms})
    return f"{run_id}:{attempt_id}"


def _add_parent_attempt(db_path: Path, *, run_attempt_id: str) -> None:
    """Give the seeded attempt a real parent row so ``parent_ref`` resolves."""
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT run_id FROM experiment_attempts WHERE id = ?",
            (run_attempt_id,),
        ).fetchone()
        assert row is not None
        run_id = row[0]
        conn.execute(
            "INSERT INTO experiment_attempts ("
            " id, run_id, parent_id, parent_ref, source_hash, kernel_code,"
            " action, config_changes_json, outcome, verified, error_message,"
            " created_at, decision_json"
            ") VALUES (?, ?, NULL, '', 'h', ?, 'initial', '{}', 'baseline',"
            " 1, '', '2026-12-01T00:00:00', '{}')",
            (f"{run_id}:parent", run_id, PARENT_KERNEL),
        )
        conn.execute(
            "UPDATE experiment_attempts SET parent_ref = ? WHERE id = ?",
            (f"{run_id}:parent", run_attempt_id),
        )
        conn.commit()
    finally:
        conn.close()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestPipelineProducesValidFiles:
    def test_certified_attempt_yields_sft_and_rl_rows(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        assert result.sft_rows >= 1
        assert result.rl_rows == 1
        assert result.validate_errors == []
        assert result.ok is True

    def test_translation_row_carries_the_pytorch_reference(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        rows = _read_jsonl(result.sft_path)
        translation = [r for r in rows if r["meta"]["kind"] == "translation"]
        assert translation, "the translation class must be produced"
        assert translation[0]["input"] == REFERENCE
        assert translation[0]["output"] == CANDIDATE_KERNEL

    def test_improvement_row_needs_a_resolvable_parent(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        attempt = _seed(db)
        _add_parent_attempt(db, run_attempt_id=attempt)
        result = run_export(db, tmp_path / "out")

        rows = _read_jsonl(result.sft_path)
        improvement = [r for r in rows if r["meta"]["kind"] == "improvement"]
        assert improvement, "a resolvable parent_ref must produce the improvement class"
        assert PARENT_KERNEL in improvement[0]["input"]

    def test_missing_parent_is_skipped_not_invented(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        reasons = {row["reason"] for row in result.skipped}
        assert "improvement_no_parent" in reasons
        rows = _read_jsonl(result.sft_path)
        assert all(r["meta"]["kind"] != "improvement" for r in rows)

    def test_rl_row_carries_contract_and_reward_spec(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        rows = _read_jsonl(result.rl_path)
        assert len(rows) == 1
        assert "contract" in rows[0]["prompt"]
        assert "parent_kernel" in rows[0]["prompt"]
        assert rows[0]["reward_spec"]["endpoint"]
        assert rows[0]["reward_spec"]["contract_digest"]

    def test_report_file_is_written(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        assert result.report_path.name == REPORT_FILENAME
        payload = json.loads(result.report_path.read_text(encoding="utf-8"))
        assert payload["sft_rows"] == result.sft_rows
        assert payload["ok"] is True
        assert payload["certify_report"]["certified"] == 1


class TestGateTwoStillFilters:
    def test_unverified_attempt_is_rejected(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db, verified=False)
        result = run_export(db, tmp_path / "out")

        assert result.certified_ids == []
        assert result.rejected[0]["reason"] == "verified_missing"
        assert result.sft_rows == 0
        assert result.rl_rows == 0

    def test_no_gain_attempt_is_rejected(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db, faster=False)
        result = run_export(db, tmp_path / "out")

        assert result.certified_ids == []
        assert result.rejected[0]["reason"] == "gain_not_robust"

    def test_platform_filter_is_honoured(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db, platform="musa")
        result = run_export(db, tmp_path / "out", platform="cuda")

        assert result.certified_ids == []
        assert result.sft_rows == 0


class TestEmptyStoreIsAValidRun:
    def test_empty_store_writes_empty_files_without_error(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        SQLiteExperienceStore(db)  # create the schema, record nothing
        result = run_export(db, tmp_path / "out")

        assert result.sft_rows == 0
        assert result.rl_rows == 0
        assert result.validate_errors == []
        assert result.ok is True
        assert result.sft_path.read_text(encoding="utf-8") == ""
        assert result.rl_path.read_text(encoding="utf-8") == ""

    def test_missing_store_is_an_empty_run(self, tmp_path: Path) -> None:
        result = run_export(tmp_path / "absent.sqlite3", tmp_path / "out")

        assert result.sft_rows == 0
        assert result.validate_errors == []
        assert result.ok is True


class TestLeakageAndPurity:
    def test_heldout_digest_collision_is_a_leak(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        baseline = run_export(db, tmp_path / "out1")
        digest = baseline.signature_digests[0]

        leaked = run_export(
            db, tmp_path / "out2",
            heldout=HeldoutSpec(digests=(digest,), label="test_holdout"),
        )
        assert leaked.leaks, "a held-out digest present in the samples must alarm"
        assert leaked.ok is False

    def test_unrelated_heldout_set_does_not_alarm(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(
            db, tmp_path / "out",
            heldout=HeldoutSpec(digests=("not-in-samples-000000",), label="clean"),
        )
        assert result.leaks == []
        assert result.ok is True

    def test_purity_meets_the_gate_for_certified_samples(self, tmp_path: Path) -> None:
        db = tmp_path / "exp.sqlite3"
        _seed(db)
        result = run_export(db, tmp_path / "out")

        assert result.purity >= MIN_PURITY


class TestCli:
    def test_cli_accepts_a_clean_store(self, tmp_path: Path, capsys) -> None:
        from scripts.e2e.export_training_data import main

        db = tmp_path / "exp.sqlite3"
        _seed(db)
        code = main(["--db", str(db), "--out", str(tmp_path / "out")])

        assert code == 0
        out = capsys.readouterr().out
        assert "ACCEPTED" in out
        assert (tmp_path / "out" / SFT_FILENAME).exists()
        assert (tmp_path / "out" / RL_FILENAME).exists()

    def test_cli_rejects_a_leaking_export(self, tmp_path: Path) -> None:
        from scripts.e2e.export_training_data import main

        db = tmp_path / "exp.sqlite3"
        _seed(db)
        digest = run_export(db, tmp_path / "probe").signature_digests[0]
        code = main([
            "--db", str(db), "--out", str(tmp_path / "out"),
            "--heldout-digests", digest,
        ])

        assert code == 1

    def test_cli_reports_a_missing_store(self, tmp_path: Path, capsys) -> None:
        from scripts.e2e.export_training_data import main

        code = main(["--db", str(tmp_path / "absent.sqlite3"),
                     "--out", str(tmp_path / "out")])

        assert code == 2
        assert "not found" in capsys.readouterr().err

    def test_cli_json_mode_emits_the_report(self, tmp_path: Path, capsys) -> None:
        from scripts.e2e.export_training_data import main

        db = tmp_path / "exp.sqlite3"
        _seed(db)
        code = main(["--db", str(db), "--out", str(tmp_path / "out"), "--json"])

        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["sft_rows"] >= 1
        assert payload["ok"] is True


class TestConsoleScriptIsDeclared:
    def test_pyproject_declares_kernelagent_export(self) -> None:
        root = Path(__file__).resolve().parents[2]
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
        assert "kernelagent-export" in text
        assert "scripts.e2e.export_training_data:main" in text