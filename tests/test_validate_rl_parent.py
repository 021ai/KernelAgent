"""D1 regression: ``validate_output_files`` must reject a parentless RL row.

The original check only asserted that the key ``parent_kernel`` was *present*,
so an empty string passed and ``validate_errors`` stayed at 0 while 21 of 55
rows were unusable.  The check now requires the value to be non-empty, unless
the row is explicitly labelled as a ``seed_fallback`` baseline.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from triton_kernel_agent.experience.format.validate import (
    _validate_rl_row,
    validate_output_files,
)


BIRTH_CELL = {
    "operator_signature_digest": "digest-abc",
    "family": "elementwise",
    "platform": "musa",
    "run_id": "r1",
    "attempt_id": "a1",
}


def _rl_row(*, parent_kernel: str = "def k0(): pass", parent_source: str | None = None) -> dict:
    meta = {
        "family": "elementwise",
        "signature_digest": "digest-abc",
        "platform": "musa",
        "birth_cell": dict(BIRTH_CELL),
        "kind": "rl",
    }
    if parent_source is not None:
        meta["parent_source"] = parent_source
    return {
        "prompt": {"contract": {"operator_signature": {"digest": "digest-abc"}},
                   "parent_kernel": parent_kernel},
        "gen_params": {"n": 8, "reasoning": "low"},
        "reward_spec": {"endpoint": "http://localhost:8765/reward",
                        "metric": "speedup_ratio_vs_parent",
                        "award_fn": "pct",
                        "contract_digest": "digest-abc"},
        "meta": meta,
    }


# --------------------------------------------------------------------------- #
# Row-level validation
# --------------------------------------------------------------------------- #
def test_non_empty_parent_passes():
    assert _validate_rl_row(_rl_row(), 1) == []


def test_empty_parent_without_source_fails():
    """The D1 blind spot: an empty parent used to pass silently."""
    errs = _validate_rl_row(_rl_row(parent_kernel=""), 1)

    assert errs
    assert any("empty parent_kernel" in e for e in errs)


def test_whitespace_only_parent_fails():
    """A blank string is as unusable as an empty one."""
    errs = _validate_rl_row(_rl_row(parent_kernel="   \n"), 1)

    assert any("empty parent_kernel" in e for e in errs)


def test_empty_parent_with_seed_fallback_passes():
    """A labelled fallback is acceptable: the loss is declared, not hidden."""
    errs = _validate_rl_row(
        _rl_row(parent_kernel="", parent_source="seed_fallback"), 1
    )

    assert errs == []


def test_empty_parent_with_unknown_source_fails():
    """Only ``seed_fallback`` excuses an empty parent."""
    errs = _validate_rl_row(
        _rl_row(parent_kernel="", parent_source="parent_ref"), 1
    )

    assert any("empty parent_kernel" in e for e in errs)


def test_missing_parent_kernel_key_still_fails():
    row = _rl_row()
    del row["prompt"]["parent_kernel"]

    errs = _validate_rl_row(row, 1)

    assert any("contract + parent_kernel" in e for e in errs)


# --------------------------------------------------------------------------- #
# File-level validation
# --------------------------------------------------------------------------- #
def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_validate_output_files_flags_parentless_rl_file(tmp_path):
    rl = _write(tmp_path / "rl_prompts.jsonl", [
        _rl_row(),
        _rl_row(parent_kernel=""),
    ])

    errors = validate_output_files(None, rl)

    assert len(errors) == 1
    assert "rl:2" in errors[0]
    assert "empty parent_kernel" in errors[0]


def test_validate_output_files_accepts_labelled_fallback_file(tmp_path):
    rl = _write(tmp_path / "rl_prompts.jsonl", [
        _rl_row(),
        _rl_row(parent_kernel="", parent_source="seed_fallback"),
    ])

    assert validate_output_files(None, rl) == []