"""Validate output files (M2.4 F7).

Checks JSONL parseability, meta completeness, filter markers, birth cell.
Returns error list (batch-friendly, no exceptions).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "format_validate_v1"

REQUIRED_META_KEYS = {"family", "signature_digest", "platform", "birth_cell", "kind"}
REQUIRED_BIRTH_CELL_KEYS = {"operator_signature_digest", "family", "platform", "run_id", "attempt_id"}


def validate_output_files(
    sft_path: str | Path | None,
    rl_path: str | Path | None,
    *,
    strict: bool = True,
) -> list[str]:
    """Validate SFT/RL JSONL output files.

    Returns list of error strings; empty list = all valid.
    """
    errors: list[str] = []

    for label, path in [("sft", sft_path), ("rl", rl_path)]:
        if path is None:
            continue
        p = Path(path)
        if not p.exists():
            errors.append(f"{label}: file not found: {p}")
            continue
        for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{label}:{lineno}: JSON parse error: {exc}")
                continue

            if label == "sft":
                errors.extend(_validate_sft_row(row, lineno))
            elif label == "rl":
                errors.extend(_validate_rl_row(row, lineno))

    return errors


def _validate_sft_row(row: dict[str, Any], lineno: int) -> list[str]:
    errs: list[str] = []
    prefix = f"sft:{lineno}"
    for key in ("instruction", "input", "output"):
        if key not in row:
            errs.append(f"{prefix}: missing key '{key}'")
    meta = row.get("meta")
    if not isinstance(meta, dict):
        errs.append(f"{prefix}: missing or invalid 'meta'")
        return errs
    missing_meta = REQUIRED_META_KEYS - set(meta.keys())
    if missing_meta:
        errs.append(f"{prefix}: meta missing keys: {sorted(missing_meta)}")
    kind = meta.get("kind", "")
    if kind not in ("translation", "improvement"):
        errs.append(f"{prefix}: meta.kind must be translation|improvement, got '{kind}'")
    bc = meta.get("birth_cell")
    if not isinstance(bc, dict):
        errs.append(f"{prefix}: meta.birth_cell missing or not a dict")
    else:
        missing_bc = REQUIRED_BIRTH_CELL_KEYS - set(bc.keys())
        if missing_bc:
            errs.append(f"{prefix}: birth_cell missing keys: {sorted(missing_bc)}")
    return errs


def _validate_rl_row(row: dict[str, Any], lineno: int) -> list[str]:
    errs: list[str] = []
    prefix = f"rl:{lineno}"
    for key in ("prompt", "gen_params", "reward_spec"):
        if key not in row:
            errs.append(f"{prefix}: missing key '{key}'")
    prompt = row.get("prompt", {})
    meta = row.get("meta")
    if not isinstance(prompt, dict) or "contract" not in prompt or "parent_kernel" not in prompt:
        errs.append(f"{prefix}: prompt must contain contract + parent_kernel")
    else:
        # D1: key presence is not enough.  An empty ``parent_kernel`` gives the
        # reward service nothing to compile or time, so every rollout scores
        # the penalty and the GRPO group advantage is identically zero.  Such
        # a row is only acceptable when it is explicitly labelled as a
        # fallback baseline, which is what ``meta.parent_source`` records.
        parent_kernel = prompt.get("parent_kernel") or ""
        parent_source = ""
        if isinstance(meta, dict):
            parent_source = meta.get("parent_source") or ""
        if not str(parent_kernel).strip() and parent_source != "seed_fallback":
            errs.append(
                f"{prefix}: empty parent_kernel without a labelled fallback "
                f"(meta.parent_source={parent_source!r})"
            )
    rs = row.get("reward_spec", {})
    if not isinstance(rs, dict) or "endpoint" not in rs:
        errs.append(f"{prefix}: reward_spec must contain endpoint")
    if not isinstance(meta, dict):
        errs.append(f"{prefix}: missing or invalid 'meta'")
    else:
        bc = meta.get("birth_cell")
        if not isinstance(bc, dict):
            errs.append(f"{prefix}: meta.birth_cell missing or not a dict")
        else:
            missing_bc = REQUIRED_BIRTH_CELL_KEYS - set(bc.keys())
            if missing_bc:
                errs.append(f"{prefix}: birth_cell missing keys: {sorted(missing_bc)}")
    return errs
