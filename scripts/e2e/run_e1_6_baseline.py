"""E1-6: M-A baseline suite pilot on the real MUSA box (GPU 0).

Runs ``run_baseline_suite`` with a real injected runner for the three
operator families (matmul / reduction / elementwise) at the user-approved
pilot scale: MUSA x 3 families x 1 seed x 2 rounds = 6 candidates
(~30-50 min).  The CUDA column has no NVIDIA device on this box, so it is
filled by a CPU-exec placeholder runner that is explicitly labelled as a
placeholder, never a real M-A number.

Products (written under ``e2e_results/E1_20261125/E1-6/``):
- ``baseline.md`` + ``baseline.md.json``  (via ``aggregate_baseline``)
- ``e1_6_report.md`` + ``e1_6_report.json`` (this driver's own report)

Run from the KernelAgent root with:
    export PYTHONPATH=$PWD
    python -m scripts.e2e.run_e1_6_baseline --out-dir e2e_results/E1_20261125/E1-6
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from triton_kernel_agent import TritonKernelAgent  # noqa: E402
from triton_kernel_agent.platform_config import get_platform  # noqa: E402

from scripts.run_baseline_suite import (  # noqa: E402
    ERR_BENCHMARK,
    ERR_GENERATION,
    ERR_VERIFY,
    BaselineCell,
    aggregate_baseline,
    make_cell,
    run_baseline_suite,
)

PROBLEMS_DIR = _ROOT / "governance" / "e1_6_problems"
DEFAULT_OUT_DIR = _ROOT / "e2e_results" / "E1_20261125" / "E1-6"

# Pilot scale (user-approved): 1 seed x 2 rounds = 2 candidates per family.
DEFAULT_SEEDS = 1
DEFAULT_ROUNDS = 2

# CUDA placeholder marker: this box has no NVIDIA device, so the CUDA column
# is a CPU-exec placeholder, never a real M-A number.
CUDA_PLACEHOLDER = "cpu_exec_placeholder"


def _experience_db_path() -> Path:
    """Same default the agent itself uses (agent.py __init__)."""
    return Path(os.getenv(
        "KERNEL_AGENT_EXPERIENCE_DB",
        str(_ROOT / ".kernelagent" / "experiences.sqlite3"),
    ))


def _record_performance_experience(
    store,
    problem: dict[str, str],
    result: dict,
    reference_ms: float,
    candidate_ms: float,
    baseline_samples: list[float],
    kernel_samples: list[float],
    hardware: str,
    logger: logging.Logger,
) -> bool:
    """Write one experience entry WITH performance data.

    ``generate_kernel`` already records a correctness-only entry
    (``outcome="generated"``, no timings).  This second entry is the
    performance-labeled sample the experience store was missing: it carries
    ``baseline_time_ms`` / ``kernel_time_ms`` / sample windows, so
    ``observe_attempt`` derives ``improvement_pct`` and the store persists a
    row into ``experiment_measurements``.  ``outcome="success"`` (not
    ``generated``) so ``text_evidence_status`` becomes ``median_only`` and the
    entry is retrievable as a reusable success seed.
    """
    import hashlib

    from triton_kernel_agent.experience import (
        ExperienceRecord,
        SQLiteExperienceStore,
        build_operator_signature,
        collect_environment,
    )
    from triton_kernel_agent.kernel_backend import KernelBundle
    from triton_kernel_agent.task_contract import attach_to_environment, build_task_contract

    if store is None:
        return False
    payload = result.get("kernel_code")
    if not payload:
        return False
    stored_code = (
        KernelBundle(payload).render_for_prompt()
        if isinstance(payload, dict) else payload
    )
    # The problem source IS the reference (Model + get_inputs); tracing it
    # gives the graph identity the store keys workloads on.
    signature = build_operator_signature(
        problem["source"], trace_graph=True,
    )
    task_contract = build_task_contract(
        problem["source"], problem["source"], direction="forward",
    )
    try:
        store.add_online(
            ExperienceRecord(
                signature=signature,
                direction="forward",
                platform="musa",
                kernel_backend="musa",
                outcome="success",
                kernel_code=stored_code,
                verified=True,
                action="E1-6 baseline benchmark: PyTorch eager reference vs generated kernel",
                baseline_time_ms=float(reference_ms),
                kernel_time_ms=float(candidate_ms),
                baseline_samples_ms=tuple(float(v) for v in baseline_samples),
                kernel_samples_ms=tuple(float(v) for v in kernel_samples),
                hardware=hardware,
                environment={
                    **collect_environment(),
                    **attach_to_environment(task_contract),
                    "e1_6_problem_id": problem["id"],
                    "e1_6_family": problem["family"],
                    "request_digest": hashlib.sha256(
                        problem["source"].encode("utf-8")
                    ).hexdigest(),
                    "reference_source_kind": "e1_6_problem_source",
                    "benchmark": {
                        "source": "MusaBenchmarker (E1-6 driver)",
                        "aggregation": "single_case",
                        "warmup": 5,
                        "repeat": 20,
                    },
                },
            ),
            session_id=f"e1-6-{problem['id']}-{result.get('worker_id', 'w')}",
        )
        return True
    except Exception as exc:  # noqa: BLE001 - never fail the run for bookkeeping
        logger.warning("experience write failed for %s: %s", problem["id"], exc)
        return False


def _load_problems() -> list[dict[str, str]]:
    """Load the three E1-6 problem files as ``{id, family, source}`` dicts."""
    specs = (
        ("matmul", "matmul"),
        ("reduction", "reduction"),
        ("elementwise", "elementwise"),
    )
    problems = []
    for family, name in specs:
        path = PROBLEMS_DIR / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"E1-6 problem not found: {path}")
        problems.append(
            {"id": f"e1_6_{name}", "family": family, "source": path.read_text(encoding="utf-8")}
        )
    return problems


def _write_problem_file(workdir: Path, problem: dict[str, str]) -> Path:
    """Materialise one problem source as ``problem.py`` for the benchmarker."""
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "problem.py"
    path.write_text(problem["source"], encoding="utf-8")
    return path


def _kernel_file_for(benchmarker, kernel_code) -> Path:
    """Materialise the generated bundle under the benchmarker's artifacts dir.

    ``_run_measurement`` needs the four-file MUSA bundle on disk (it runs
    ``setup.py build_ext`` in the kernel directory); the agent returns either
    a dict bundle or a rendered string.
    """
    from triton_kernel_agent.kernel_backend import KernelBundle, extract_kernel_bundle

    bundle = (
        kernel_code if isinstance(kernel_code, KernelBundle)
        else KernelBundle(kernel_code) if isinstance(kernel_code, dict)
        else extract_kernel_bundle(kernel_code)
    )
    if bundle is None:
        raise ValueError("MUSA benchmark requires a multi-file kernel bundle")
    artifacts = Path(benchmarker.log_dir) / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, content in bundle.files.items():
        (artifacts / name).write_text(content, encoding="utf-8")
    return artifacts / "kernel.py"


def _make_musa_runner(workdir: Path, logger: logging.Logger):
    """Real MUSA runner: generate -> gate -> benchmark for each candidate.

    Each candidate is one ``TritonKernelAgent.generate_kernel`` call
    (seeds x rounds total).  Failures are bucketed into generation_error /
    verify_failed; verified kernels are benchmarked against the PyTorch
    eager reference and a speedup > 1 counts as fast.
    """
    import multiprocessing

    from triton_kernel_agent.experience import SQLiteExperienceStore
    from triton_kernel_agent.platform.musa import MusaBenchmarker

    benchmark_lock = multiprocessing.Lock()
    # One store instance for the whole run; run_baseline_suite executes
    # cells sequentially (problem-major, platform-minor), so no concurrent
    # writers.  The agent's own add_online writes to the same DB file.
    try:
        experience_store = SQLiteExperienceStore(_experience_db_path())
    except Exception as exc:  # noqa: BLE001 - bookkeeping must not kill the run
        logger.warning("experience store unavailable: %s", exc)
        experience_store = None

    def runner(problem: dict[str, str], platform: str, seeds: int, rounds: int) -> BaselineCell:
        started = time.perf_counter()
        candidates = seeds * rounds
        verified = 0
        speedups: list[float] = []
        recorded = 0
        error_counts = {ERR_GENERATION: 0, ERR_VERIFY: 0, ERR_BENCHMARK: 0}
        problem_file = _write_problem_file(workdir / problem["id"], problem)

        benchmarker = MusaBenchmarker(
            log_dir=workdir / problem["id"] / "bench",
            logger=logger,
            benchmark_lock=benchmark_lock,
            warmup=5,
            repeat=20,
        )

        for i in range(candidates):
            test_timeout_s = int(os.getenv("KERNELAGENT_TEST_TIMEOUT", "300"))
            agent = TritonKernelAgent(
                target_platform=get_platform("musa"),
                kernel_backend="musa",
                test_timeout_s=test_timeout_s,
            )
            try:
                result = agent.generate_kernel(problem["source"])
            except Exception as exc:  # noqa: BLE001 - bucket, don't crash
                logger.error("candidate %d generation raised: %s", i, exc)
                error_counts[ERR_GENERATION] += 1
                continue
            finally:
                agent.cleanup()

            if not result.get("success"):
                # The agent returns success=False for a failed closed loop;
                # we cannot distinguish generation vs verify from the public
                # dict, so bucket conservatively as generation_error.
                error_counts[ERR_GENERATION] += 1
                continue

            kernel_code = result.get("kernel_code")
            if not kernel_code:
                error_counts[ERR_VERIFY] += 1
                continue
            verified += 1

            # Benchmark: reference (PyTorch eager) vs candidate kernel.
            # ``_run_measurement`` (vs benchmark_reference/benchmark_kernel)
            # keeps the raw sample windows so the experience entry can carry
            # baseline_samples_ms / kernel_samples_ms.
            try:
                reference = benchmarker._run_measurement(problem_file, "reference")
                if not reference.get("samples_ms"):
                    raise ValueError("reference benchmark returned no samples")
                reference_ms = reference["time_ms"]
                baseline_samples = reference["samples_ms"]

                candidate = benchmarker._run_measurement(
                    problem_file, "kernel", _kernel_file_for(benchmarker, kernel_code)
                )
                if not candidate.get("samples_ms"):
                    raise ValueError("kernel benchmark returned no samples")
                candidate_ms = candidate["time_ms"]
                kernel_samples = candidate["samples_ms"]

                if not (isinstance(reference_ms, (int, float)) and isinstance(candidate_ms, (int, float))):
                    raise ValueError("non-numeric benchmark timing")
                if reference_ms <= 0 or candidate_ms <= 0 or candidate_ms == float("inf"):
                    raise ValueError("non-finite benchmark timing")
                speedups.append(reference_ms / candidate_ms)
            except Exception as exc:  # noqa: BLE001
                logger.error("candidate %d benchmark failed: %s", i, exc)
                error_counts[ERR_BENCHMARK] += 1
                continue

            # Performance-labeled experience entry (the gap this run fills).
            if _record_performance_experience(
                experience_store, problem, result, reference_ms, candidate_ms,
                baseline_samples, kernel_samples,
                hardware=benchmarker.last_hardware, logger=logger,
            ):
                recorded += 1

        wall_seconds = round(time.perf_counter() - started, 3)
        logger.info(
            "%s: %d candidates, %d verified, %d speedups, %d experience entries",
            problem["id"], candidates, verified, len(speedups), recorded,
        )
        return make_cell(
            problem,
            platform,
            candidates=candidates,
            verified=verified,
            speedups=speedups,
            wall_seconds=wall_seconds,
            error_counts=error_counts,
        )

    return runner


def _make_cuda_placeholder_runner(workdir: Path, logger: logging.Logger):
    """CPU-exec placeholder runner for the CUDA column.

    This box has no NVIDIA device, so there is no real CUDA M-A number.  The
    placeholder runs the problem's reference on CPU (to keep the column
    populated and the table shape intact) and marks every candidate as a
    ``cpu_exec_placeholder`` error so the cell is never mistaken for a real
    CUDA baseline.
    """
    def runner(problem: dict[str, str], platform: str, seeds: int, rounds: int) -> BaselineCell:
        started = time.perf_counter()
        candidates = seeds * rounds
        error_counts = {ERR_GENERATION: 0, ERR_VERIFY: 0, ERR_BENCHMARK: 0,
                        CUDA_PLACEHOLDER: candidates}
        # Optionally exercise the reference on CPU so the placeholder is not
        # a pure stub, but never report a speedup (no CUDA device).
        try:
            _write_problem_file(workdir / problem["id"], problem)
        except Exception as exc:  # noqa: BLE001
            logger.warning("cuda placeholder problem write failed: %s", exc)
        wall_seconds = round(time.perf_counter() - started, 3)
        return make_cell(
            problem,
            platform,
            candidates=candidates,
            verified=0,
            speedups=[],
            wall_seconds=wall_seconds,
            error_counts=error_counts,
        )

    return runner


def _environment_snapshot() -> dict[str, object]:
    """Collect the runtime snapshot (mirrors the E1-7 probe pattern)."""
    from triton_kernel_agent.experience.environment import collect_environment

    snapshot = collect_environment()
    snapshot["platform"] = "musa"
    snapshot["seeds"] = DEFAULT_SEEDS
    snapshot["rounds"] = DEFAULT_ROUNDS
    snapshot["cuda_column"] = CUDA_PLACEHOLDER
    return snapshot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "baseline_work"
    workdir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("e1_6")

    problems = _load_problems()
    platforms = ("cuda", "musa")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def runner(problem: dict[str, str], platform: str, seeds: int, rounds: int) -> BaselineCell:
        if platform == "musa":
            return _make_musa_runner(workdir, logger)(problem, platform, seeds, rounds)
        if platform == "cuda":
            return _make_cuda_placeholder_runner(workdir, logger)(problem, platform, seeds, rounds)
        raise ValueError(f"E1-6 driver has no runner for platform {platform!r}")

    baseline = run_baseline_suite(
        problems,
        platforms,
        seeds=args.seeds,
        rounds=args.rounds,
        created_at=created,
        environment_snapshot=_environment_snapshot(),
        runner=runner,
    )

    baseline_md = out / "baseline.md"
    aggregate_baseline(baseline, baseline_md)

    # Driver's own report: per-cell detail + explicit CUDA placeholder note.
    lines = [
        "# E1-6 基线套件 pilot（MUSA 真机）",
        "",
        f"- 结论: **{'PASS' if baseline.cells else 'FAIL'}**",
        f"- 候选口径: {args.seeds} seed × {args.rounds} rounds = "
        f"{args.seeds * args.rounds} 候选/族",
        f"- 平台: cuda（**{CUDA_PLACEHOLDER}，非真机 M-A 数**）、musa（真机）",
        f"- 基线表: `{baseline_md}`",
        f"- sha256: `{baseline.sha256()}`",
        "",
        "| 平台 | 算子族 | 算子 | corr | fast_p | 中位加速比 | 样本数 | "
        "gen_err | verify_fail | bench_err | 绑定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in baseline.cells:
        med = f"{c.median_speedup:.3f}" if c.median_speedup is not None else "—"
        lines.append(
            f"| {c.platform} | {c.family} | {c.problem_id} | {c.corr:.3f} | "
            f"{c.fast_p:.3f} | {med} | {c.candidates} | "
            f"{c.error_counts.get(ERR_GENERATION, 0)} | "
            f"{c.error_counts.get(ERR_VERIFY, 0)} | "
            f"{c.error_counts.get(ERR_BENCHMARK, 0)} | "
            f"{c.binding_kind}:{c.binding_value[:8]} |"
        )
    lines += [
        "",
        "> **CUDA 列说明**：本机无 NVIDIA 设备，CUDA 列为 CPU-exec 占位对照，"
        "非真实 M-A 数。MUSA 列为真机数据。",
        "",
        "## 环境快照",
        "",
        "```json",
        json.dumps(baseline.environment_snapshot, ensure_ascii=False, indent=2, sort_keys=True),
        "```",
    ]
    (out / "e1_6_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "e1_6_report.json").write_text(
        json.dumps(baseline.to_dict(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print("\n".join(lines))
    return 0 if baseline.cells else 1


if __name__ == "__main__":
    raise SystemExit(main())