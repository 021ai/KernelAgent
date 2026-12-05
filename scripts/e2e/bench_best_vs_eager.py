#!/usr/bin/env python
"""Standalone benchmark: best generated kernel vs the real PyTorch eager reference.

Why this script exists
----------------------
``OptimizationManager`` reports two speedups, and the one printed as
``Speedup vs initial kernel`` is measured against the **LLM seed kernel**, not
against PyTorch.  A slow seed therefore inflates the headline number.  This
script re-measures the *best* kernel of a finished family against the *real*
PyTorch eager reference, on a device of its own, so the paper can quote an
independent ``vs eager`` figure.

Methodology
-----------
It reuses the framework's own measurement entry point verbatim
(``triton_kernel_agent.platform.musa._BENCHMARK_SCRIPT``), so the timing
semantics are identical to the in-run numbers: one warmup, then three
``musa.Event`` windows of ``repeat`` iterations each, per case, aggregated by
``case_suite.benchmark_cases``.

The two roles are then interleaved in the framework's AB/BA schedule
(``measurement_policy.BLOCKS`` blocks, alternating order) and judged with
``measurement_policy.compare()``, which is the same rule the optimizer uses to
decide whether a candidate is genuinely faster.

Isolation
---------
The script never touches the running data-generation job: it pins itself to a
different MUSA device via ``MUSA_VISIBLE_DEVICES`` (default ``1``) and writes
only into its own ``--out-dir``.

Usage
-----
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python scripts/e2e/bench_best_vs_eager.py \
        --family convolution \
        --work-dir e2e_results/B5_20261204b/card0/work/convolution \
        --gpu-id 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ``torch_musa`` must be importable in the child processes; the parent only
# needs the pure-python helpers, so the backend autoload stays off.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

from triton_kernel_agent.measurement_policy import (  # noqa: E402
    BLOCKS,
    WINDOWS,
    compare,
)
from triton_kernel_agent.platform.musa import _BENCHMARK_SCRIPT  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, help="operator family name")
    ap.add_argument(
        "--work-dir",
        required=True,
        help="per-family work dir holding problem.py and opt/program_database.json",
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="where to materialise the bundle (default: <work-dir>/bench_vs_eager)",
    )
    ap.add_argument("--gpu-id", type=int, default=1, help="MUSA device to pin to")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument(
        "--program-id",
        default="",
        help="program to benchmark (default: the fastest in program_database.json)",
    )
    ap.add_argument(
        "--seed",
        action="store_true",
        help="benchmark the LLM seed kernel (seed_kernel.txt) instead of a program",
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="write the result mapping here (default: <out-dir>/result.json)",
    )
    return ap.parse_args(argv)


def _load_best_program(work_dir: Path, program_id: str) -> dict:
    db_path = work_dir / "opt" / "program_database.json"
    if not db_path.is_file():
        raise SystemExit(f"program database not found: {db_path}")
    programs = json.loads(db_path.read_text(encoding="utf-8"))["programs"]
    if not programs:
        raise SystemExit(f"program database is empty: {db_path}")
    if program_id:
        for program in programs:
            if program.get("program_id") == program_id:
                return program
        raise SystemExit(f"program {program_id!r} not in {db_path}")
    return min(programs, key=lambda p: p["metrics"]["time_ms"])


def _load_seed_program(work_dir: Path) -> dict:
    """Wrap ``seed_kernel.txt`` in the same shape as a database program."""
    seed_path = work_dir / "seed_kernel.txt"
    if not seed_path.is_file():
        raise SystemExit(f"seed kernel not found: {seed_path}")
    return {
        "program_id": "seed",
        "kernel_code": seed_path.read_text(encoding="utf-8"),
        "metrics": {"time_ms": float("nan")},
    }


def _materialise(program: dict, out_dir: Path) -> Path:
    """Write the four-file bundle plus the framework's benchmark harness."""
    from triton_kernel_agent import case_suite, kernel_call_binding
    from triton_kernel_agent.kernel_backend import extract_kernel_bundle

    bundle = extract_kernel_bundle(program["kernel_code"])
    if bundle is None:
        raise SystemExit("best program does not carry a complete native bundle")
    artifacts = out_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, content in bundle.files.items():
        (artifacts / name).write_text(content, encoding="utf-8")
    (artifacts / "musa_benchmark.py").write_text(_BENCHMARK_SCRIPT, encoding="utf-8")
    shutil.copy2(Path(kernel_call_binding.__file__), artifacts / "kernel_call_binding.py")
    shutil.copy2(case_suite.__file__, artifacts / "kernel_case_suite.py")
    return artifacts


def _build(artifacts: Path) -> None:
    build = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=artifacts,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if build.returncode != 0:
        raise SystemExit(
            "extension build failed:\n" + (build.stderr or build.stdout)[-3000:]
        )


def _measure_once(
    artifacts: Path,
    problem_file: Path,
    mode: str,
    warmup: int,
    repeat: int,
    env: dict[str, str],
) -> dict:
    cmd = [
        sys.executable,
        str(artifacts / "musa_benchmark.py"),
        str(problem_file),
        mode,
        str(warmup),
        str(repeat),
    ]
    if mode == "kernel":
        cmd.append(str(artifacts / "kernel.py"))
    result = subprocess.run(
        cmd, cwd=artifacts, capture_output=True, text=True, timeout=900, env=env
    )
    if result.returncode != 0:
        raise SystemExit(
            f"{mode} benchmark exited {result.returncode}:\n{result.stderr[-3000:]}"
        )
    return json.loads(result.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    work_dir = Path(args.work_dir).resolve()
    problem_file = work_dir / "problem.py"
    if not problem_file.is_file():
        raise SystemExit(f"problem file not found: {problem_file}")
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else work_dir / ("bench_seed_vs_eager" if args.seed else "bench_vs_eager")
    )

    program = (
        _load_seed_program(work_dir)
        if args.seed
        else _load_best_program(work_dir, args.program_id)
    )
    print(f"[bench] family          : {args.family}")
    print(f"[bench] program         : {program['program_id']}")
    in_run = program["metrics"]["time_ms"]
    print(
        f"[bench] in-run time_ms  : "
        f"{'n/a' if in_run != in_run else f'{in_run:.6f}'}"
    )
    print(f"[bench] device          : MUSA_VISIBLE_DEVICES={args.gpu_id}")

    artifacts = _materialise(program, out_dir)
    _build(artifacts)

    env = {**os.environ, "MUSA_VISIBLE_DEVICES": str(args.gpu_id)}
    history: dict[str, list[dict]] = {"reference": [], "kernel": []}
    schedule: list[dict] = []
    for block in range(BLOCKS):
        order = ("reference", "kernel") if block % 2 == 0 else ("kernel", "reference")
        for role in order:
            payload = _measure_once(
                artifacts, problem_file, role, args.warmup, args.repeat, env
            )
            history[role].append(payload)
            schedule.append({"block": block, "role": role})
            print(
                f"[bench] block {block} {role:<9} "
                f"median={payload['time_ms']:.6f} ms  "
                f"samples={[round(x, 6) for x in payload['samples_ms']]}"
            )

    def flatten(records: list[dict]) -> list[float]:
        return [float(x) for record in records for x in record["samples_ms"]]

    reference_samples = flatten(history["reference"])
    kernel_samples = flatten(history["kernel"])
    reference_ms = statistics.median(reference_samples)
    kernel_ms = statistics.median(kernel_samples)
    speedup = reference_ms / kernel_ms if kernel_ms > 0 else float("inf")

    verdict = compare(reference_samples, kernel_samples, interleaved=True)

    result = {
        "family": args.family,
        "program_id": program["program_id"],
        "in_run_time_ms": None if in_run != in_run else in_run,
        "gpu_id": args.gpu_id,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "blocks": BLOCKS,
        "windows_per_block": WINDOWS,
        "schedule": schedule,
        "reference_ms": reference_ms,
        "kernel_ms": kernel_ms,
        "speedup_vs_eager": speedup,
        "reference_samples_ms": reference_samples,
        "kernel_samples_ms": kernel_samples,
        "reference_block_medians_ms": [
            statistics.median(flatten([record])) for record in history["reference"]
        ],
        "kernel_block_medians_ms": [
            statistics.median(flatten([record])) for record in history["kernel"]
        ],
        "verdict": verdict,
        "hardware": history["kernel"][-1].get("hardware", ""),
    }

    json_out = Path(args.json_out).resolve() if args.json_out else out_dir / "result.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("=" * 68)
    print(f"  family            : {args.family}  ({program['program_id']})")
    print(f"  hardware          : {result['hardware']}")
    print(f"  PyTorch eager     : {reference_ms:.6f} ms")
    print(f"  best kernel       : {kernel_ms:.6f} ms")
    print(f"  speedup vs eager  : {speedup:.3f}x")
    print(
        f"  in-run time_ms    : "
        f"{'n/a' if in_run != in_run else f'{in_run:.6f} ms'}"
    )
    print(f"  policy verdict    : {verdict['status']} ({verdict['reason']})")
    if "gain_pct" in verdict:
        print(f"  gain envelope     : {verdict['gain_envelope_pct']}")
    print(f"  result json       : {json_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())