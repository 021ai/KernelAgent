#!/usr/bin/env python
"""Merge several B5 export directories into one consolidated data asset.

``run_b5_scale.py`` writes one export directory per ``--out-dir``, so a run
that is split across cards (or resumed family by family) leaves the training
data scattered over several ``export/`` folders:

    e2e_results/B5_20261204b/card0/export/sft_samples.jsonl
    e2e_results/B5_20261204b/card0/export/rl_prompts.jsonl
    e2e_results/B5_20261204b/card1/export/sft_samples.jsonl
    ...

This script folds them into a single directory with three files:

    <out>/sft_samples.jsonl   merged SFT rows (translation + improvement)
    <out>/rl_prompts.jsonl    merged RL rows
    <out>/all_samples.jsonl   every row in one file, tagged with ``task``
    <out>/merge_manifest.json provenance: which inputs, how many rows, dedup

Deduplication key is ``(task, kind, attempt_id)``.  ``attempt_id`` is the
ledger key ``{run_id}:{local_id}``, so the same certified attempt exported
twice (e.g. a resumed run re-certifying history) collapses to one row.

Usage::

    python -m scripts.e2e.merge_export \
        --inputs e2e_results/B5_20261204b/card0/export \
                 e2e_results/B5_20261204b/card1/export \
        --out e2e_results/B5_20261204b/merged

    # or discover every export dir under a root
    python -m scripts.e2e.merge_export --root e2e_results/B5_20261204b \
        --out e2e_results/B5_20261204b/merged
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SFT_FILENAME = "sft_samples.jsonl"
RL_FILENAME = "rl_prompts.jsonl"
ALL_FILENAME = "all_samples.jsonl"
MANIFEST_FILENAME = "merge_manifest.json"


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield every non-empty JSON object in ``path``; skip malformed lines."""
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                print(f"warn: {path}:{lineno} is not valid JSON, skipped",
                      file=sys.stderr)


def _row_key(task: str, row: dict[str, Any]) -> tuple[str, str, str]:
    """Stable identity of one training row.

    ``attempt_id`` lives in ``meta.birth_cell``; a row without one cannot be
    deduplicated, so it is keyed by its own content hash instead of being
    silently dropped.
    """
    meta = row.get("meta") or {}
    birth = meta.get("birth_cell") or {}
    attempt_id = str(birth.get("attempt_id") or "")
    kind = str(meta.get("kind") or "")
    if attempt_id:
        return (task, kind, attempt_id)
    return (task, kind, f"content:{hash(json.dumps(row, sort_keys=True))}")


def _discover(root: Path) -> list[Path]:
    """Every directory under ``root`` that holds an export JSONL."""
    found = {
        path.parent
        for name in (SFT_FILENAME, RL_FILENAME)
        for path in root.rglob(name)
    }
    return sorted(found)


def merge(inputs: list[Path], out_dir: Path) -> dict[str, Any]:
    """Fold ``inputs`` into ``out_dir``; return the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, str, str]] = set()
    sft_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    per_input: list[dict[str, Any]] = []
    duplicates = 0

    for directory in inputs:
        sft_path = directory / SFT_FILENAME
        rl_path = directory / RL_FILENAME
        added_sft = added_rl = 0
        for task, path, bucket in (
            ("sft", sft_path, sft_rows),
            ("rl", rl_path, rl_rows),
        ):
            if not path.is_file():
                continue
            for row in _iter_jsonl(path):
                key = _row_key(task, row)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                bucket.append(row)
                all_rows.append({"task": task, **row})
                if task == "sft":
                    added_sft += 1
                else:
                    added_rl += 1
        per_input.append({
            "dir": str(directory),
            "sft_rows": added_sft,
            "rl_rows": added_rl,
        })

    def _write(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write(out_dir / SFT_FILENAME, sft_rows)
    _write(out_dir / RL_FILENAME, rl_rows)
    _write(out_dir / ALL_FILENAME, all_rows)

    by_family = Counter(
        str((row.get("meta") or {}).get("family") or "unknown") for row in all_rows
    )
    by_kind = Counter(
        str((row.get("meta") or {}).get("kind") or "unknown") for row in all_rows
    )
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "out_dir": str(out_dir),
        "inputs": per_input,
        "sft_rows": len(sft_rows),
        "rl_rows": len(rl_rows),
        "all_rows": len(all_rows),
        "duplicates_dropped": duplicates,
        "by_family": dict(sorted(by_family.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "files": {
            "sft": str(out_dir / SFT_FILENAME),
            "rl": str(out_dir / RL_FILENAME),
            "all": str(out_dir / ALL_FILENAME),
        },
    }
    (out_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Merge B5 export directories into one consolidated asset",
    )
    ap.add_argument("--inputs", nargs="*", default=[],
                    help="export directories to merge")
    ap.add_argument("--root", default="",
                    help="discover every export dir under this root instead")
    ap.add_argument("--out", required=True, help="output directory")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    inputs = [Path(p) for p in args.inputs]
    if args.root:
        inputs.extend(_discover(Path(args.root)))
    # Preserve order but drop repeats so a dir passed twice is not counted twice.
    unique: list[Path] = []
    for path in inputs:
        resolved = path.resolve()
        if resolved not in {p.resolve() for p in unique}:
            unique.append(path)
    if not unique:
        print("error: no export directories found", file=sys.stderr)
        return 2

    manifest = merge(unique, Path(args.out))
    print(f"merged {len(unique)} export dir(s) -> {args.out}")
    for entry in manifest["inputs"]:
        print(f"  {entry['dir']}: sft={entry['sft_rows']} rl={entry['rl_rows']}")
    print(f"  sft_rows={manifest['sft_rows']} rl_rows={manifest['rl_rows']} "
          f"all_rows={manifest['all_rows']} "
          f"duplicates_dropped={manifest['duplicates_dropped']}")
    print(f"  by_family={manifest['by_family']}")
    print(f"  by_kind={manifest['by_kind']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())