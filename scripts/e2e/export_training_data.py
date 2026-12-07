#!/usr/bin/env python
"""A13: production export CLI — real experience store -> training data.

    kernelagent-export --db .kernelagent/experiences.sqlite3 --out e2e_results/export

Chains the whole L4 path in one command: gate-2 certification, SFT/RL
rendering, JSONL writing, output validation, leakage audit and purity, then
writes ``certify_report.json``.  Exit code is 0 only when the run is accepted
(no validation error, no leak, purity above the gate).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triton_kernel_agent.experience.export.audit import HeldoutSpec  # noqa: E402
from triton_kernel_agent.experience.export.pipeline import (  # noqa: E402
    MIN_PURITY,
    run_export,
)

DEFAULT_DB = PROJECT_ROOT / ".kernelagent" / "experiences.sqlite3"
DEFAULT_OUT = PROJECT_ROOT / "e2e_results" / "export"


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export certified training data from the experience store",
    )
    ap.add_argument("--db", default=str(DEFAULT_DB),
                    help="experience store (default: ./.kernelagent/experiences.sqlite3)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output directory for the JSONL files and report")
    ap.add_argument("--platform", default="", help="only export this platform")
    ap.add_argument("--since", default="", help="only attempts created at/after this timestamp")
    ap.add_argument("--require-gate1", action="store_true",
                    help="reject attempts whose platform has no certified hw_kb entry")
    ap.add_argument("--heldout-digests", default="",
                    help="comma-separated held-out signature digests")
    ap.add_argument("--heldout-families", default="",
                    help="comma-separated held-out operator families")
    ap.add_argument("--heldout-label", default="heldout", help="label for the held-out set")
    ap.add_argument("--allow-empty-heldout", action="store_true",
                    help="explicitly allow an empty heldout declaration "
                         "(disables the leakage audit; recorded in the report)")
    ap.add_argument("--group-size", type=int, default=8, help="RL group size (GRPO n)")
    ap.add_argument("--reward-endpoint", default="http://localhost:8765/reward",
                    help="reward microservice endpoint recorded in reward_spec")
    ap.add_argument("--no-strict-improvement", action="store_true",
                    help="relax the improvement filter to verified-only (control arm)")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)

    db_path = Path(args.db).resolve()
    if not db_path.exists():
        print(f"error: experience store not found: {db_path}", file=sys.stderr)
        return 2

    heldout = HeldoutSpec(
        digests=_split(args.heldout_digests),
        families=_split(args.heldout_families),
        label=args.heldout_label,
    )
    # D2: an empty spec makes check_leakage a no-op, so ``leaks == 0`` would
    # prove nothing.  Require an explicit opt-out instead of a silent default.
    if not heldout.declared and not args.allow_empty_heldout:
        ap.error(
            "refusing to export without a heldout declaration: pass "
            "--heldout-families/--heldout-digests, or --allow-empty-heldout "
            "to explicitly disable the leakage audit"
        )
    result = run_export(
        db_path,
        Path(args.out).resolve(),
        platform=args.platform,
        since=args.since,
        require_gate1=args.require_gate1,
        heldout=heldout,
        group_size=args.group_size,
        reward_endpoint=args.reward_endpoint,
        strict_improvement=not args.no_strict_improvement,
    )

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        report = result.certify_report
        print(f"store            : {db_path}")
        print(f"out dir          : {result.out_dir}")
        print(f"attempts         : {report.get('total_attempts', 0)}")
        print(f"certified        : {report.get('certified', 0)}")
        print(f"rejected         : {report.get('rejected', 0)}"
              f"  {report.get('rejection_reasons', {})}")
        print(f"sft rows         : {result.sft_rows}  -> {result.sft_path}")
        print(f"rl rows          : {result.rl_rows}  -> {result.rl_path}")
        print(f"skipped          : {len(result.skipped)}")
        print(f"validate errors  : {len(result.validate_errors)}")
        for err in result.validate_errors[:10]:
            print(f"  - {err}")
        print(f"leaks            : {len(result.leaks)}")
        print(f"purity           : {result.purity:.3f} (gate {MIN_PURITY})")
        print(f"report           : {result.report_path}")
        print(f"verdict          : {'ACCEPTED' if result.ok else 'REJECTED'}")

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())