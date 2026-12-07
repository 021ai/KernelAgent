"""M1.5-F1: baseline suite orchestration + M-A gate report rendering.

Freezes the "generate -> gate -> benchmark" closed loop for a selected
operator set (three families: matmul / reduction / elementwise) across
platforms, recording corr / fast_p / median speedup per
(problem, platform) combination.  This table is the comparison starting
point for the phase-2 main table.

Metric definitions (fixed up front, per the design doc):
- corr    = candidates passing sandbox verification / total candidates
- fast_p  = verified kernels with speedup > 1 vs PyTorch eager / verified
- candidates per run = NUM_KERNEL_SEEDS x MAX_REFINEMENT_ROUNDS

Negative results (generation_error / verify_failed / benchmark_error)
are counted and reported as-is.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zjlab_agent.artifacts.files import DataclassSnapshot

SCHEMA_VERSION = "baseline_suite_v1"

# Error classification buckets for negative results.
ERR_GENERATION = "generation_error"
ERR_VERIFY = "verify_failed"
ERR_BENCHMARK = "benchmark_error"


@dataclass(frozen=True)
class BaselineCell(DataclassSnapshot):
    """One (problem, platform) combination's frozen numbers."""

    problem_id: str
    family: str  # matmul | reduction | elementwise
    platform: str
    candidates: int
    verified: int
    fast_count: int  # verified kernels with speedup > 1
    median_speedup: float | None
    corr: float  # verified / candidates
    fast_p: float  # fast_count / verified (0.0 when verified == 0)
    wall_seconds: float
    binding_kind: str  # "contract_digest" | "problem_hash"
    binding_value: str
    error_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class BaselineReport(DataclassSnapshot):
    """The full M-A baseline report."""

    schema_version: str
    created_at: str
    seeds: int
    rounds: int
    candidates_per_run: int
    environment_snapshot: dict[str, Any]
    optimization_rounds: str  # "deferred(R1)" until M1.2 closes on hardware
    cells: tuple[BaselineCell, ...]

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["cells"] = [c.to_dict() for c in self.cells]
        return d

    def sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _problem_hash(problem_source: str) -> str:
    return hashlib.sha256(problem_source.encode()).hexdigest()[:24]


def run_baseline_suite(
    problems: list[dict[str, str]],
    platforms: tuple[str, ...],
    *,
    seeds: int,
    rounds: int,
    created_at: str = "",
    environment_snapshot: dict[str, Any] | None = None,
    runner: Callable[[dict[str, str], str, int, int], BaselineCell] | None = None,
) -> BaselineReport:
    """Run the baseline closed loop for each (problem, platform) pair.

    ``runner`` is the injection point: on real hardware it drives
    get_platform(p) -> generate -> verify -> benchmark_pair; in CPU tests
    a stub supplies synthetic BaselineCells.  Each problem dict carries
    id/family/source and optionally contract_digest.
    """
    cells: list[BaselineCell] = []
    for problem in problems:
        for platform in platforms:
            if runner is None:
                raise ValueError(
                    "run_baseline_suite requires an injected runner; "
                    "the default closed loop needs a hardware platform"
                )
            cell = runner(problem, platform, seeds, rounds)
            # Binding is a publication precondition: never allow an
            # unbound baseline into the report.
            if not cell.binding_kind:
                raise ValueError(
                    f"baseline cell {problem['id']}/{platform} has empty "
                    "binding_kind; unbound baselines must not be published"
                )
            cells.append(cell)
    return BaselineReport(
        schema_version=SCHEMA_VERSION,
        created_at=created_at,
        seeds=seeds,
        rounds=rounds,
        candidates_per_run=seeds * rounds,
        environment_snapshot=environment_snapshot or {},
        optimization_rounds="deferred(R1)",
        cells=tuple(cells),
    )


def make_cell(
    problem: dict[str, str],
    platform: str,
    *,
    candidates: int,
    verified: int,
    speedups: list[float],
    wall_seconds: float,
    contract_digest: str = "",
    error_counts: dict[str, int] | None = None,
) -> BaselineCell:
    """Assemble one BaselineCell with derived metrics and binding.

    Binding prefers the M1.1 contract digest; when the contract set is not
    ready it degrades to the problem source hash, and ``binding_kind``
    records which source was used.
    """
    fast_count = sum(1 for s in speedups if s > 1.0)
    median_speedup = None
    if speedups:
        ordered = sorted(speedups)
        mid = len(ordered) // 2
        median_speedup = (
            ordered[mid]
            if len(ordered) % 2
            else (ordered[mid - 1] + ordered[mid]) / 2
        )
    if contract_digest:
        binding_kind, binding_value = "contract_digest", contract_digest
    else:
        binding_kind = "problem_hash"
        binding_value = _problem_hash(problem.get("source", ""))
    return BaselineCell(
        problem_id=problem["id"],
        family=problem["family"],
        platform=platform,
        candidates=candidates,
        verified=verified,
        fast_count=fast_count,
        median_speedup=median_speedup,
        corr=(verified / candidates) if candidates else 0.0,
        fast_p=(fast_count / verified) if verified else 0.0,
        wall_seconds=wall_seconds,
        binding_kind=binding_kind,
        binding_value=binding_value,
        error_counts=error_counts or {},
    )


def aggregate_baseline(baseline: BaselineReport, out_md: Path) -> Path:
    """Render the M-A gate table: platform x family x {corr, fast_p, ...}.

    The header structure deliberately matches the phase-2 main table so it
    can be reused directly as the comparison starting point.  A machine-
    readable JSON sidecar is written next to the Markdown (M0 dual-artifact
    rule), and the JSON can be re-consumed idempotently.
    """
    lines = [
        f"# 基线报告 {baseline.schema_version}",
        "",
        f"> 生成时间：{baseline.created_at}　候选口径：{baseline.seeds}×"
        f"{baseline.rounds}={baseline.candidates_per_run}　优化轮："
        f"{baseline.optimization_rounds}　sha256：`{baseline.sha256()}`",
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
    if baseline.environment_snapshot:
        lines += [
            "",
            "## 环境快照",
            "",
            "```json",
            json.dumps(baseline.environment_snapshot, ensure_ascii=False,
                       indent=2, sort_keys=True),
            "```",
        ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = out_md.with_suffix(out_md.suffix + ".json")
    sidecar.write_text(
        json.dumps(baseline.to_dict(), ensure_ascii=False, indent=2,
                   sort_keys=True),
        encoding="utf-8",
    )
    return out_md
