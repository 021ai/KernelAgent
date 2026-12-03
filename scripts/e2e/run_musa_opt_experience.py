"""MUSA optimization-loop re-test: fill the missing experience knowledge columns.

Why this script exists
----------------------
The E1-6 baseline driver (``scripts/e2e/run_e1_6_baseline.py``) used the
single-shot ``TritonKernelAgent.generate_kernel`` path.  That path only does
generate -> verify -> benchmark, so the experience rows it writes carry timing
fields but leave the *knowledge* columns empty:

    lesson, bottleneck, profiler_metrics_json, config_changes_json,
    error_message, action (a fixed boilerplate string)

Those columns are produced by the **optimization loop**
(``OptimizationManager.run_optimization``), specifically by
``OptimizationManager._record_experiences`` which reads:

    lesson            <- reflexion["lessons"] / reflexion["reasoning"]
    bottleneck        <- attempt["bottleneck_category"]   (MusaBottleneckAnalyzer)
    action            <- attempt["recommended_fix"]
    profiler_metrics  <- attempt["compute_sol_pct" / "memory_sol_pct" / ...]
    config_changes    <- attempt["config_changes"]

This driver re-runs the same three E1-6 operator families through the real
optimization loop on the MUSA box so those columns get populated, then reports
before/after non-empty counts straight from the ``experience_cases`` view.

Pipeline per problem
--------------------
1. Materialise ``problem.py`` (the E1-6 KernelBench-style source) on disk.
2. Generate a seed kernel with ``TritonKernelAgent.generate_kernel`` on the
   MUSA backend (experience memory disabled so the seed does not add a
   duplicate ``outcome="generated"`` row).
3. Render the seed bundle to the ``FILE: <name>`` + fenced form that
   ``run_optimization`` expects for ``initial_kernel``.
4. Build a KernelBench-style ``test_code`` that uses ``device="musa"``
   (``.to("cuda")`` raises on MUSA: "PyTorch is not linked with support for
   cuda devices").  ``run_optimization`` additionally appends the
   deterministic ``case_suite.suite_test`` companion, which is the
   authoritative correctness gate on MUSA.
5. Run ``OptimizationManager.run_optimization`` with ``platform="musa"`` and
   the shared experience DB.  The loop's BottleneckAnalyzer + profiler +
   reflexion populate the knowledge columns via ``_record_experiences``.

Run from the KernelAgent root:

    export PYTHONPATH=$PWD
    python -m scripts.e2e.run_musa_opt_experience \
        --out-dir e2e_results/E1_20261125/E1-6-opt

Pilot scale (cheap): 1 beam member x 1 bottleneck x 1 model x 1 sample = 1
worker, ``--max-rounds 2``.  Raise ``--max-rounds`` / ``--num-bottlenecks``
for richer data at proportionally higher LLM cost.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

# Load .env BEFORE argparse reads OPENAI_MODEL.  ``TritonKernelAgent`` calls
# ``load_dotenv()`` itself, but ``--openai-model``'s default is evaluated at
# argparse time, so without this the seed would use DeepSeek while the
# OptimizationManager fell back to the hardcoded "claude-opus-4.5".
try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except Exception:  # noqa: BLE001 - .env is optional
    pass

PROBLEMS_DIR = _ROOT / "governance" / "e1_6_problems"
DEFAULT_OUT_DIR = _ROOT / "e2e_results" / "E1_20261125" / "E1-6-opt"

# The three E1-6 families, in the same order the baseline driver used.
PROBLEM_SPECS = (
    ("matmul", "matmul"),
    ("reduction", "reduction"),
    ("elementwise", "elementwise"),
)

# Per-family comparison tolerance, applied through the case suite's own
# override env vars (``KERNELAGENT_VERIFY_RTOL`` / ``KERNELAGENT_VERIFY_ATOL``).
#
# Why matmul needs one: on this MUSA build the *reference* ``a @ b`` is itself
# low precision.  Measured against an fp64 exact product on 512x512 fp32
# operands, ``a @ b`` differs by up to 8.48e-2 absolute (mean 1.38e-2, max
# relative 77.7) -- and toggling ``torch.backends.cuda.matmul.allow_tf32``
# changes nothing, so it is not a TF32 switch we can turn off.  The default
# policy (``torch_dtype_default``: fp32 rtol=1.3e-6, atol=1e-5) therefore
# rejects *any* kernel that is more accurate than the reference: the seed
# kernels accumulated in double and were marked 99.9% mismatched.  atol=1e-1
# is the smallest round value that accepts the reference against fp64, so it
# is the honest floor for this operator on this hardware.
#
# reduction/elementwise are elementwise-stable and pass at the default
# tolerance, so they keep it -- relaxing them would weaken the gate for no
# reason.
TOLERANCE_BY_FAMILY: dict[str, dict[str, float]] = {
    "matmul": {"rtol": 1e-2, "atol": 1e-1},
}

# Columns this re-test is meant to fill.  ``experience_cases`` is a VIEW, so
# these names match the view's projection (see experience/store.py).
KNOWLEDGE_COLUMNS = (
    "lesson",
    "bottleneck",
    "profiler_metrics_json",
    "config_changes_json",
    "error_message",
)


# ---------------------------------------------------------------------------
# Experience DB helpers
# ---------------------------------------------------------------------------
def _experience_db_path() -> Path:
    """Same default the agent / OptimizationManager use."""
    return Path(
        os.getenv(
            "KERNEL_AGENT_EXPERIENCE_DB",
            str(_ROOT / ".kernelagent" / "experiences.sqlite3"),
        )
    )


def _knowledge_stats(db_path: Path) -> dict[str, int]:
    """Count non-empty knowledge columns in the ``experience_cases`` view.

    Returns ``{"rows": N, "<column>": non_empty_count, ...}``.  A missing DB or
    view yields zeros so the driver can run before the first write.
    """
    stats: dict[str, int] = {"rows": 0}
    for column in KNOWLEDGE_COLUMNS:
        stats[column] = 0
    if not db_path.is_file():
        return stats
    try:
        with sqlite3.connect(str(db_path)) as conn:
            cur = conn.execute("SELECT COUNT(*) FROM experience_cases")
            stats["rows"] = int(cur.fetchone()[0])
            for column in KNOWLEDGE_COLUMNS:
                # ``profiler_metrics_json`` defaults to '{}' and
                # ``config_changes_json`` to '{}'/'[]' when empty, so treat
                # those sentinels as empty too.
                cur = conn.execute(
                    f"SELECT COUNT(*) FROM experience_cases "
                    f"WHERE {column} IS NOT NULL "
                    f"AND TRIM({column}) NOT IN ('', '{{}}', '[]', 'null')"
                )
                stats[column] = int(cur.fetchone()[0])
    except sqlite3.Error as exc:  # noqa: BLE001 - stats must never kill the run
        logging.getLogger("musa_opt").warning("knowledge stats failed: %s", exc)
    return stats


# ---------------------------------------------------------------------------
# Problem / test materialisation
# ---------------------------------------------------------------------------
def _load_problems(selected: list[str] | None) -> list[dict[str, str]]:
    """Load the E1-6 problem files as ``{id, family, source}`` dicts."""
    problems: list[dict[str, str]] = []
    for family, name in PROBLEM_SPECS:
        if selected and family not in selected:
            continue
        path = PROBLEMS_DIR / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"E1-6 problem not found: {path}")
        problems.append(
            {
                "id": f"e1_6_{name}",
                "family": family,
                "source": path.read_text(encoding="utf-8"),
            }
        )
    if not problems:
        raise ValueError(f"No problems selected (available: {[f for f, _ in PROBLEM_SPECS]})")
    return problems


def _write_problem_file(workdir: Path, problem: dict[str, str]) -> Path:
    """Materialise one problem source as ``problem.py`` for verifier/benchmarker."""
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "problem.py"
    path.write_text(problem["source"], encoding="utf-8")
    return path


# KernelBench-style correctness test.  ``device="musa"`` is mandatory: on the
# MUSA build ``.to("cuda")`` raises "PyTorch is not linked with support for
# cuda devices".  All three E1-6 problems are parameter-free (get_init_inputs
# returns []), so a plain positional call is the correct binding.
#
# Inputs MUST be moved with ``kernel_case_suite.move`` rather than
# ``x.to(device)``: ``test_validation.validate_test_layout`` rejects
# ``.to()/.cuda()/.cpu()`` on anything derived from ``get_inputs()`` because a
# plain ``.to()`` can silently change strides for sliced/non-contiguous inputs.
# ``move`` allocates with ``empty_strided`` and copies under ``no_grad``, so
# strides are preserved.  ``worker.py`` copies ``case_suite`` into the verify
# dir as ``kernel_case_suite.py``, so the import resolves at runtime.
_TEST_TEMPLATE = '''"""Correctness test for the E1-6 {family} kernel (MUSA)."""

import sys

import torch

from kernel_case_suite import move
from problem import Model, get_inputs, get_init_inputs
from kernel import kernel_function


def test_kernel():
    device = "musa"
    model = Model(*get_init_inputs()).to(device)
    inputs = move(get_inputs(), device)
    with torch.no_grad():
        ref_output = model(*inputs)
    kernel_output = kernel_function(*inputs)
    # In-place kernels may return None; assume the first input was mutated.
    if kernel_output is None:
        kernel_output = inputs[0]
    # Read the tolerance the run is actually scored with instead of hardcoding
    # one: the case-suite companion gate and this test must agree, and on MUSA
    # the fp32 matmul reference is itself only accurate to ~8e-2 absolute.
    from kernel_case_suite import verify_tolerance
    tolerance = verify_tolerance()
    if torch.allclose(ref_output, kernel_output, **tolerance):
        print("PASS")
        return True
    max_diff = (ref_output - kernel_output).abs().max().item()
    print(f"FAIL: max difference = {{max_diff}} (tolerance {{tolerance}})")
    return False


if __name__ == "__main__":
    sys.exit(0 if test_kernel() else 1)
'''


def _build_test_code(problem: dict[str, str]) -> str:
    return _TEST_TEMPLATE.format(family=problem["family"])


def _apply_tolerance(family: str) -> dict[str, float]:
    """Install the family's tolerance into the case-suite override env vars.

    The authoritative correctness gate on MUSA is the ``suite_test`` companion
    that ``run_optimization`` appends, and it reads its tolerance from
    ``KERNELAGENT_VERIFY_RTOL`` / ``KERNELAGENT_VERIFY_ATOL`` via
    ``case_suite.default_tolerance()``.  Setting the env vars (rather than
    editing the generated test) is what actually changes the gate; the
    generated test is pinned to the same values so both agree.

    Returns the tolerance in force (``{}`` when the family keeps the default).
    """
    tolerance = TOLERANCE_BY_FAMILY.get(family, {})
    for key, name in (("rtol", "KERNELAGENT_VERIFY_RTOL"), ("atol", "KERNELAGENT_VERIFY_ATOL")):
        if key in tolerance:
            os.environ[name] = repr(float(tolerance[key]))
        else:
            os.environ.pop(name, None)
    return tolerance


# ---------------------------------------------------------------------------
# Seed kernel generation
# ---------------------------------------------------------------------------
def _render_initial_kernel(kernel_code) -> str:
    """Render a generated MUSA bundle to the ``FILE: <name>`` prompt form.

    ``run_optimization`` takes ``initial_kernel: str``; the MUSA backend works
    on a four-file bundle, so a dict payload is rendered with
    ``KernelBundle.render_for_prompt`` (the exact form ``extract_kernel_bundle``
    parses back).
    """
    from triton_kernel_agent.kernel_backend import KernelBundle

    if isinstance(kernel_code, str):
        return kernel_code
    if isinstance(kernel_code, dict):
        return KernelBundle(kernel_code).render_for_prompt()
    raise TypeError(f"Unsupported kernel payload type: {type(kernel_code)!r}")


def _generate_seed(problem: dict[str, str], workdir: Path, logger: logging.Logger) -> str | None:
    """Generate a correctness-verified seed kernel on the MUSA backend."""
    from triton_kernel_agent import TritonKernelAgent
    from triton_kernel_agent.platform_config import get_platform

    agent = TritonKernelAgent(
        target_platform=get_platform("musa"),
        kernel_backend="musa",
        test_timeout_s=int(os.getenv("KERNELAGENT_TEST_TIMEOUT", "300")),
        # The seed is not the data we want; keep the DB clean of a duplicate
        # ``outcome="generated"`` row.  The optimization loop records the
        # knowledge-bearing rows.
        enable_experience_memory=False,
        log_dir=str(workdir / "seed_agent"),
    )
    try:
        result = agent.generate_kernel(problem["source"])
    except Exception as exc:  # noqa: BLE001 - report, don't crash the suite
        logger.error("%s: seed generation raised: %s", problem["id"], exc)
        return None
    finally:
        try:
            agent.cleanup()
        except Exception:  # noqa: BLE001
            pass

    if not result.get("success") or not result.get("kernel_code"):
        logger.error("%s: seed generation failed (success=%s)", problem["id"], result.get("success"))
        return None
    return _render_initial_kernel(result["kernel_code"])


# ---------------------------------------------------------------------------
# Optimization loop
# ---------------------------------------------------------------------------
def _run_one(
    problem: dict[str, str],
    workdir: Path,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> dict:
    """Generate a seed, then run the optimization loop for one problem."""
    from triton_kernel_agent.opt_manager import OptimizationManager

    started = time.perf_counter()
    problem_file = _write_problem_file(workdir, problem)
    # Must run before the seed agent and the optimization loop: both spawn
    # subprocesses that inherit this environment, and the case-suite companion
    # gate resolves its tolerance from it at import time.
    tolerance = _apply_tolerance(problem["family"])
    test_code = _build_test_code(problem)

    record: dict = {
        "problem_id": problem["id"],
        "family": problem["family"],
        "problem_file": str(problem_file),
        "status": "pending",
        "seed_generated": False,
        "optimization": None,
        "error": "",
        "tolerance": tolerance or {"policy": "torch_dtype_default"},
    }

    initial_kernel = _generate_seed(problem, workdir, logger)
    if not initial_kernel:
        record["status"] = "seed_failed"
        record["error"] = "seed kernel generation failed"
        record["wall_seconds"] = round(time.perf_counter() - started, 3)
        return record
    record["seed_generated"] = True
    (workdir / "seed_kernel.txt").write_text(initial_kernel, encoding="utf-8")

    # beam_search worker count must equal
    #   num_expanding_parents x num_bottlenecks x len(models) x samples_per_prompt
    # With models=None the expansion list is [None] (length 1).
    num_workers = (
        args.num_expanding_parents
        * args.num_bottlenecks
        * 1
        * args.samples_per_prompt
    )
    strategy_config = {
        "num_top_kernels": args.num_top_kernels,
        "num_expanding_parents": args.num_expanding_parents,
        "num_bottlenecks": args.num_bottlenecks,
        "samples_per_prompt": args.samples_per_prompt,
    }

    manager = OptimizationManager(
        strategy="beam_search",
        num_workers=num_workers,
        max_rounds=args.max_rounds,
        log_dir=workdir / "opt",
        strategy_config=strategy_config,
        openai_model=args.openai_model,
        platform="musa",
        gpu_ids=[args.gpu_id],
        experience_db_path=_experience_db_path(),
        enable_experience_memory=True,
        # CRITICAL: the manager picks its mp primitives from this kwarg BEFORE
        # platform resolution.  Without it, cuda/fork primitives are used and
        # MusaWorkerRunner asserts (MUSA must use spawn).
        target_platform="musa",
        kernel_backend="musa",
        # CRITICAL: OptimizationWorker defaults to test_timeout_s=30, but a
        # cold MUSA extension build (mcc + nvcc-style compile of kernel.mu)
        # alone takes ~30s, so every verification attempt timed out and the
        # whole round produced zero valid kernels.  Forward the same budget
        # the seed agent uses.
        test_timeout_s=int(os.getenv("KERNELAGENT_TEST_TIMEOUT", "300")),
    )

    try:
        result = manager.run_optimization(
            initial_kernel=initial_kernel,
            problem_file=problem_file,
            test_code=test_code,
            max_rounds=args.max_rounds,
        )
        record["optimization"] = {
            "success": bool(result.get("success")),
            "best_time_ms": result.get("best_time_ms"),
            "total_rounds": result.get("total_rounds"),
            "top_kernels": len(result.get("top_kernels") or []),
        }
        record["status"] = "ok" if result.get("success") else "optimization_failed"
    except Exception as exc:  # noqa: BLE001 - one family must not kill the suite
        logger.exception("%s: optimization raised", problem["id"])
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["wall_seconds"] = round(time.perf_counter() - started, 3)
    return record


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _write_report(out_dir: Path, records: list[dict], before: dict, after: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experience_db": str(_experience_db_path()),
        "knowledge_columns": list(KNOWLEDGE_COLUMNS),
        "before": before,
        "after": after,
        "delta": {k: after.get(k, 0) - before.get(k, 0) for k in before},
        "records": records,
    }
    (out_dir / "musa_opt_experience.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# MUSA optimization-loop re-test — experience knowledge columns",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- Experience DB: `{payload['experience_db']}`",
        "",
        "## Knowledge-column fill (non-empty rows in `experience_cases`)",
        "",
        "| column | before | after | delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for column in ("rows", *KNOWLEDGE_COLUMNS):
        lines.append(
            f"| `{column}` | {before.get(column, 0)} | {after.get(column, 0)} | "
            f"{after.get(column, 0) - before.get(column, 0):+d} |"
        )
    lines += [
        "",
        "## Per-problem results",
        "",
        "| problem | family | status | seed | rounds | best_ms | wall_s |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rec in records:
        opt = rec.get("optimization") or {}
        best = opt.get("best_time_ms")
        best_str = f"{best:.4f}" if isinstance(best, (int, float)) else "-"
        lines.append(
            f"| `{rec['problem_id']}` | {rec['family']} | {rec['status']} | "
            f"{'yes' if rec['seed_generated'] else 'no'} | "
            f"{opt.get('total_rounds', '-')} | {best_str} | {rec.get('wall_seconds', '-')} |"
        )
    errors = [r for r in records if r.get("error")]
    if errors:
        lines += ["", "## Errors", ""]
        for rec in errors:
            lines.append(f"- `{rec['problem_id']}`: {rec['error']}")
    (out_dir / "musa_opt_experience.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Report output directory")
    parser.add_argument("--work-dir", type=Path, default=None, help="Scratch dir (default: <out-dir>/work)")
    parser.add_argument(
        "--problems",
        nargs="*",
        default=None,
        help="Subset of families to run (matmul reduction elementwise). Default: all.",
    )
    parser.add_argument("--max-rounds", type=int, default=2, help="Optimization rounds per problem")
    parser.add_argument("--num-top-kernels", type=int, default=1, help="Beam width")
    parser.add_argument("--num-expanding-parents", type=int, default=1, help="Parents expanded per round")
    parser.add_argument("--num-bottlenecks", type=int, default=1, help="Bottleneck directions per parent")
    parser.add_argument("--samples-per-prompt", type=int, default=1, help="LLM draws per (parent,bottleneck)")
    parser.add_argument("--gpu-id", type=int, default=0, help="MUSA device index")
    parser.add_argument(
        "--openai-model",
        default=os.getenv("OPENAI_MODEL", "claude-opus-4.5"),
        help="LLM model for bottleneck analysis / reflexion",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only materialise problems/tests and print the plan; no LLM calls.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("musa_opt")

    # CRITICAL: resolve to absolute paths.  ``VerificationWorker._run_test``
    # runs the test subprocess with ``cwd=self.workdir`` but passes the test
    # file path verbatim; a *relative* workdir therefore makes the child
    # resolve ``<workdir>/<workdir>/test_kernel.py`` and every verification
    # dies with ``FileNotFoundError`` inside ``runpy.run_path``.  The pilot
    # run used an absolute ``--out-dir`` (/tmp/...) and passed, which is why
    # this only showed up on the full run.
    out_dir: Path = Path(args.out_dir).expanduser().resolve()
    work_dir: Path = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else (out_dir / "work")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    problems = _load_problems(args.problems)
    db_path = _experience_db_path()

    num_workers = (
        args.num_expanding_parents * args.num_bottlenecks * 1 * args.samples_per_prompt
    )
    logger.info("=" * 78)
    logger.info("MUSA optimization-loop re-test")
    logger.info("  problems      : %s", [p["id"] for p in problems])
    logger.info("  experience DB : %s", db_path)
    logger.info("  max_rounds    : %d", args.max_rounds)
    logger.info("  workers/round : %d", num_workers)
    logger.info("  model         : %s", args.openai_model)
    logger.info("  out_dir       : %s", out_dir)
    logger.info("=" * 78)

    if args.dry_run:
        for problem in problems:
            pdir = work_dir / problem["id"]
            problem_file = _write_problem_file(pdir, problem)
            (pdir / "test_kernel.py").write_text(_build_test_code(problem), encoding="utf-8")
            logger.info("[dry-run] %s -> %s", problem["id"], problem_file)
        logger.info("[dry-run] no LLM calls made; exiting")
        return 0

    before = _knowledge_stats(db_path)
    logger.info("knowledge columns BEFORE: %s", before)

    records: list[dict] = []
    for problem in problems:
        logger.info("-" * 78)
        logger.info("Running %s (%s)", problem["id"], problem["family"])
        record = _run_one(problem, work_dir / problem["id"], args, logger)
        records.append(record)
        logger.info(
            "%s: status=%s seed=%s wall=%.1fs",
            problem["id"],
            record["status"],
            record["seed_generated"],
            record.get("wall_seconds", 0.0),
        )

    after = _knowledge_stats(db_path)
    logger.info("knowledge columns AFTER: %s", after)

    _write_report(out_dir, records, before, after)
    logger.info("Report written to %s", out_dir / "musa_opt_experience.md")

    ok = sum(1 for r in records if r["status"] == "ok")
    logger.info("Done: %d/%d problems optimized successfully", ok, len(records))
    return 0 if ok == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())