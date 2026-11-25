"""Platform smoke suite for the three-platform governance stack (M0).

Runs the minimal "generation → gate → (one paired benchmark)" pipeline
for one platform and aggregates per-platform reports into
``governance/smoke_matrix.md``. This is the CI entry point for the
DoD "CI 三平台冒烟绿" and is also runnable locally without GitHub
Actions (图纸 §7: CI 是自动化包装而非唯一入口).

Run with ``python -m scripts.run_platform_smoke --help`` from the repo root.

Design notes (阶段1_功能模块0 §3.2):
- Smoke content is deliberately minimal: one fixed problem per platform
  (``governance/smoke_problems/<platform>.py``), generation via
  ``TritonKernelAgent.generate_kernel``, gate = ``success and verified``,
  then a single ``benchmark_pair`` when the platform has a real machine.
- The generation step is injectable: ``run_smoke_suite`` accepts a
  ``generator`` callable so CPU CI can stub the LLM call (fake provider
  惯例) while real machines run the full agent.
- The benchmark step is injectable too (``benchmarker_factory``); when a
  platform's stack is not registered (xpu pre-M1.4) or no real machine is
  present, the lane degrades to ``skipped_benchmark`` instead of FAIL —
  the R2 预案降级语义 shared with M1.4.
- ``SmokeReport`` serializes to ``out_dir/smoke_report.json``; the
  aggregate matrix marks the whole run red if any lane FAILs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from triton_kernel_agent.platform_config import get_platform

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SMOKE_PROBLEMS_DIR = REPO_ROOT / "governance" / "smoke_problems"
DEFAULT_OUT_DIR = REPO_ROOT / "governance" / "smoke_reports"
DEFAULT_MATRIX_MD = REPO_ROOT / "governance" / "smoke_matrix.md"

# Lanes where the platform stack is not yet registered (M1.4 will flip
# xpu to a real lane). These degrade to skipped_benchmark, never FAIL.
PENDING_PLATFORMS = ("xpu",)

BENCHMARK_SKIPPED = "skipped_benchmark"
BENCHMARK_OK = "ok"
BENCHMARK_FAIL = "fail"
BENCHMARK_UNAVAILABLE = "unavailable"


def _finite_or_none(value: Any) -> float | None:
    """Normalize timings for JSON: non-finite numbers become ``None``.

    ``float('inf')`` is not valid JSON and, more importantly, an infinite
    timing means the measurement failed rather than that the kernel is
    slow (E-008).
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class Generator(Protocol):
    """Minimal contract for the generation step (injectable for CPU CI)."""

    def __call__(self, problem_description: str) -> dict[str, Any]: ...


@dataclass
class SmokeReport:
    """One platform's smoke outcome (serialized to smoke_report.json)."""

    platform: str
    generation_ok: bool = False
    verification_ok: bool = False
    benchmark_status: str = BENCHMARK_UNAVAILABLE
    benchmark_timings: dict[str, Any] = field(default_factory=dict)
    log_dir: str = ""
    duration_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SmokeReport":
        known = {f for f in cls.__dataclass_fields__}  # noqa: C416
        return cls(**{k: v for k, v in payload.items() if k in known})

    @property
    def passed(self) -> bool:
        """Lane verdict: generation+gate must pass; benchmark may skip."""
        return self.generation_ok and self.verification_ok and self.benchmark_status != BENCHMARK_FAIL


def _default_generator(platform: str) -> Generator:
    """Build the real generation entry point for *platform*.

    Uses the public ``TritonKernelAgent.generate_kernel`` with the
    platform's native kernel backend (musa → "musa" bundle backend,
    cuda/xpu → "triton"). Returns the agent's result dict, whose
    ``success`` flag is the gate.
    """

    def generate(problem_description: str) -> dict[str, Any]:
        from triton_kernel_agent import TritonKernelAgent  # noqa: PLC0415

        kernel_backend = "musa" if platform == "musa" else "triton"
        # Real-machine test execution (import torch_musa + extension load +
        # kernel run) easily exceeds the 30s library default on MUSA, so the
        # smoke lane exposes the timeout as an env knob (default 300s).
        test_timeout_s = int(os.getenv("KERNELAGENT_TEST_TIMEOUT", "300"))
        agent = TritonKernelAgent(
            target_platform=get_platform(platform),
            kernel_backend=kernel_backend,
            test_timeout_s=test_timeout_s,
        )
        try:
            return agent.generate_kernel(problem_description)
        finally:
            agent.cleanup()

    return generate


def _default_benchmarker_factory(
    platform: str, log_dir: Path | None = None
) -> Callable[[], Any] | None:
    """Resolve the platform benchmarker from the component registry.

    Returns ``None`` when the platform stack is not registered (xpu
    pre-M1.4) so the lane degrades to ``skipped_benchmark``.
    """
    if platform in PENDING_PLATFORMS:
        return None
    from triton_kernel_agent.platform.registry import registry  # noqa: PLC0415

    if not registry.has("benchmarker", platform):
        return None

    def factory() -> Any:
        import logging  # noqa: PLC0415

        return registry.create(
            "benchmarker",
            platform,
            log_dir=log_dir or DEFAULT_OUT_DIR / platform,
            logger=logging.getLogger(f"smoke.{platform}"),
            benchmark_lock=__import__("multiprocessing").Lock(),
        )

    return factory


def run_smoke_suite(
    platform: str,
    out_dir: Path,
    smoke_problem: Path | None = None,
    generator: Generator | None = None,
    benchmarker_factory: Callable[[], Any] | None = None,
    run_benchmark: bool = True,
) -> SmokeReport:
    """Run the minimal smoke pipeline for one platform.

    Steps: load the fixed problem → generate (injectable) → gate on
    ``success`` → optionally one ``benchmark_pair`` (injectable factory;
    unregistered stacks degrade to ``skipped_benchmark``).
    """
    platform_config = get_platform(platform)  # validates the platform name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / platform
    log_dir.mkdir(parents=True, exist_ok=True)

    problem_path = Path(smoke_problem) if smoke_problem else DEFAULT_SMOKE_PROBLEMS_DIR / f"{platform}.py"
    report = SmokeReport(platform=platform_config.name, log_dir=str(log_dir))

    started = time.perf_counter()
    try:
        if not problem_path.exists():
            raise FileNotFoundError(f"smoke problem not found: {problem_path}")
        problem_description = problem_path.read_text(encoding="utf-8")

        generate = generator if generator is not None else _default_generator(platform)
        result = generate(problem_description) or {}
        report.generation_ok = bool(result.get("success"))
        # The agent's gate is success=True, which by contract means the
        # kernel passed verification (agent.py returns success only for a
        # verified kernel). Keep both fields explicit for the matrix.
        report.verification_ok = bool(result.get("success")) and bool(
            result.get("kernel_code")
        )
        report.log_dir = str(result.get("session_dir") or log_dir)

        if not report.generation_ok:
            report.error = str(result.get("message") or "generation failed")
        elif run_benchmark:
            factory = (
                benchmarker_factory
                if benchmarker_factory is not None
                else _default_benchmarker_factory(platform, log_dir)
            )
            if factory is None:
                # R2 预案: unregistered stack degrades, never FAILs the lane.
                report.benchmark_status = BENCHMARK_SKIPPED
            else:
                benchmarker = factory()
                before, after = benchmarker.benchmark_pair(
                    result["kernel_code"], result["kernel_code"], problem_path
                )
                report.benchmark_timings = {
                    "parent_time_ms": _finite_or_none(before.get("time_ms")),
                    "candidate_time_ms": _finite_or_none(after.get("time_ms")),
                    "hardware": after.get("hardware", ""),
                }
                reason = after.get("error") or before.get("error")
                if reason or report.benchmark_timings["candidate_time_ms"] is None:
                    # A measurement that produced no finite timing is a lane
                    # failure, not a "slow kernel" result.
                    report.benchmark_status = BENCHMARK_FAIL
                    report.error = (
                        "benchmark produced no usable timing: "
                        f"{reason or 'non-finite time_ms'}"
                    )
                else:
                    report.benchmark_status = BENCHMARK_OK
    except Exception as exc:  # noqa: BLE001 - smoke must report, not crash
        report.error = f"{type(exc).__name__}: {exc}"
        # ``smoke_report.json`` only keeps the one-line message; dump the full
        # traceback so the run log identifies the exact frame that failed.
        traceback.print_exc()
        if not report.generation_ok:
            report.benchmark_status = BENCHMARK_UNAVAILABLE
        else:
            # Generation passed but a later step (benchmark) blew up:
            # that is a real lane failure, not a degradation.
            report.benchmark_status = BENCHMARK_FAIL
    finally:
        report.duration_s = round(time.perf_counter() - started, 3)
        (out_dir / "smoke_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def aggregate_smoke_reports(reports: list[SmokeReport], out_md: Path) -> Path:
    """Aggregate per-platform reports into the smoke matrix table.

    Any lane with ``passed=False`` marks the whole matrix red (DoD:
    "CI 三平台冒烟绿" 的可视化判据).
    """
    out_md = Path(out_md)
    lines = [
        "# 平台冒烟矩阵（smoke_matrix）",
        "",
        "> 由 `scripts.run_platform_smoke aggregate` 生成；任一 FAIL 即整体红。",
        "",
        "| 平台 | 生成 | 门禁 | 基准 | 基准耗时(ms) | 冒烟耗时(s) | 日志 | 错误 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for report in reports:
        timings = report.benchmark_timings or {}
        candidate_ms = timings.get("candidate_time_ms")
        timing_cell = "—" if candidate_ms is None else f"{candidate_ms:.4f}"
        lines.append(
            "| {platform} | {gen} | {gate} | {bench} | {timing} | {duration} | {log} | {err} |".format(
                platform=report.platform,
                gen="✅" if report.generation_ok else "❌",
                gate="✅" if report.verification_ok else "❌",
                bench={
                    BENCHMARK_OK: "✅",
                    BENCHMARK_SKIPPED: "⏭ skipped",
                    BENCHMARK_FAIL: "❌",
                    BENCHMARK_UNAVAILABLE: "—",
                }.get(report.benchmark_status, report.benchmark_status),
                timing=timing_cell,
                duration=f"{report.duration_s:.1f}",
                log=report.log_dir or "—",
                err=(report.error or "—").replace("|", "\\|")[:120],
            )
        )
    overall = "✅ ALL GREEN" if all(r.passed for r in reports) else "❌ HAS FAILURES"
    lines += ["", f"**整体判定：{overall}**", ""]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        default=None,
        help="Run a single platform lane (default: aggregate existing reports)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--smoke-problem", type=Path, default=None)
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Generation+gate only (CPU CI mode)",
    )
    parser.add_argument(
        "--matrix-md",
        type=Path,
        default=DEFAULT_MATRIX_MD,
        help="Aggregate output matrix (governance/smoke_matrix.md)",
    )
    args = parser.parse_args(argv)

    if args.platform:
        report = run_smoke_suite(
            args.platform,
            args.out_dir,
            smoke_problem=args.smoke_problem,
            run_benchmark=not args.skip_benchmark,
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    reports = []
    for path in sorted(args.out_dir.glob("*/smoke_report.json")):
        reports.append(SmokeReport.from_dict(json.loads(path.read_text(encoding="utf-8"))))
    if not reports:
        print(json.dumps({"error": f"no smoke reports under {args.out_dir}"}, ensure_ascii=False))
        return 2
    matrix = aggregate_smoke_reports(reports, args.matrix_md)
    overall_ok = all(r.passed for r in reports)
    print(json.dumps({"matrix": str(matrix), "all_passed": overall_ok}, ensure_ascii=False))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
