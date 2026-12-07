"""M1.5-F2: productivity statistics over the experiment ledger.

Read-only SQL over the five ledger tables (experiment_db.py).  Measures:
- candidates per run (vs the W x R ~ 40 planning figure);
- verification pass rate (verified attempts / total attempts), cross-
  checked against experience_retrieval_events generation outcomes;
- exportable best-step sample rate: attempts whose paired measurement
  improvement clears the MAD threshold (>= MIN_GAIN_PCT = 2.0);
- per-platform / per-family buckets;
- supply-side calibration: measured exportable-per-run vs the plan's
  "4-6 per run, 20k samples need 3-5k runs" estimate.

CPU-runnable; ``--since`` slices by time so M-A / M-C / M-D each get a
report and productivity drift is visible.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zjlab_agent.artifacts.files import DataclassSnapshot

SCHEMA_VERSION = "productivity_v1"

# Plan estimate from the design doc section 3.4, kept next to the measured
# correction so the two are always compared side by side.
PLAN_EXPORTABLE_PER_RUN_LOW = 4.0
PLAN_EXPORTABLE_PER_RUN_HIGH = 6.0
PLAN_TARGET_SAMPLES = 20000

# Exportable best-step threshold: paired-measurement improvement at or
# above the measurement policy's minimum gain (interleaved_mad_v1).
MIN_GAIN_PCT = 2.0


@dataclass(frozen=True)
class BucketStats(DataclassSnapshot):
    """Per-bucket (platform or family) productivity numbers."""

    bucket: str
    runs: int
    attempts: int
    verified: int
    exportable: int


@dataclass(frozen=True)
class ProductivityReport(DataclassSnapshot):
    """The full productivity report."""

    schema_version: str
    created_at: str
    since: str
    platform: str
    runs: int
    attempts: int
    candidates_per_run: float
    verified: int
    pass_rate: float  # verified / attempts
    exportable: int
    exportable_rate: float  # exportable / attempts
    exportable_per_run: float
    supply_runs_for_20k: float | None  # 20000 / exportable_per_run
    plan_estimate_runs: str  # "3334-5000" from the plan's 4-6/run
    cross_check_delta: float | None  # ledger pass rate - event pass rate
    cross_check_status: str  # "ok" | "unavailable"
    by_platform: tuple[BucketStats, ...] = field(default_factory=tuple)
    by_family: tuple[BucketStats, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["by_platform"] = [b.to_dict() for b in self.by_platform]
        d["by_family"] = [b.to_dict() for b in self.by_family]
        return d

    def sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _bucket_rows(
    connection: sqlite3.Connection, key_expr: str, since: str, platform: str
) -> list[tuple[str, int, int, int, int]]:
    """Aggregate runs/attempts/verified/exportable grouped by a workload key."""
    where = "WHERE r.created_at >= ?" if since else "WHERE 1=1"
    params: list[Any] = [since] if since else []
    if platform:
        where += " AND w.platform = ?"
        params.append(platform)
    sql = f"""
        SELECT {key_expr} AS bucket,
               COUNT(DISTINCT r.id) AS runs,
               COUNT(a.id) AS attempts,
               SUM(a.verified) AS verified,
               SUM(CASE WHEN m.kernel_ms IS NOT NULL AND m.baseline_ms IS NOT NULL
                        AND (m.baseline_ms - m.kernel_ms) / m.baseline_ms * 100.0
                            >= {MIN_GAIN_PCT}
                   THEN 1 ELSE 0 END) AS exportable
        FROM experiment_runs r
        JOIN experiment_workloads w ON r.workload_id = w.id
        LEFT JOIN experiment_attempts a ON a.run_id = r.id
        LEFT JOIN experiment_measurements m ON m.attempt_id = a.id
        {where}
        GROUP BY bucket
        ORDER BY bucket
    """
    return [(row[0], row[1], row[2], row[3] or 0, row[4] or 0)
            for row in connection.execute(sql, params).fetchall()]


def _event_pass_rate(
    connection: sqlite3.Connection, since: str
) -> float | None:
    """Generation-stage outcome pass rate from retrieval events, if any."""
    where = "WHERE stage = 'generation'"
    params: list[Any] = []
    if since:
        where += " AND created_at >= ?"
        params.append(since)
    try:
        rows = connection.execute(
            f"SELECT outcome_json FROM experience_retrieval_events {where}",
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        return None
    if not rows:
        return None
    total = 0
    passed = 0
    for (outcome_json,) in rows:
        try:
            outcome = json.loads(outcome_json or "{}")
        except (TypeError, ValueError):
            continue
        total += 1
        if outcome.get("success") and outcome.get("verified"):
            passed += 1
    return (passed / total) if total else None


def cmd_productivity(
    connection: sqlite3.Connection,
    *,
    since: str = "",
    platform: str = "",
    created_at: str = "",
) -> ProductivityReport:
    """Measure productivity over the ledger (read-only)."""
    where = "WHERE r.created_at >= ?" if since else "WHERE 1=1"
    params: list[Any] = [since] if since else []
    if platform:
        where += " AND w.platform = ?"
        params.append(platform)
    totals = connection.execute(
        f"""
        SELECT COUNT(DISTINCT r.id), COUNT(a.id), SUM(a.verified),
               SUM(CASE WHEN m.kernel_ms IS NOT NULL AND m.baseline_ms IS NOT NULL
                        AND (m.baseline_ms - m.kernel_ms) / m.baseline_ms * 100.0
                            >= {MIN_GAIN_PCT}
                   THEN 1 ELSE 0 END)
        FROM experiment_runs r
        JOIN experiment_workloads w ON r.workload_id = w.id
        LEFT JOIN experiment_attempts a ON a.run_id = r.id
        LEFT JOIN experiment_measurements m ON m.attempt_id = a.id
        {where}
        """,
        params,
    ).fetchone()
    runs = totals[0] or 0
    attempts = totals[1] or 0
    verified = totals[2] or 0
    exportable = totals[3] or 0
    pass_rate = (verified / attempts) if attempts else 0.0
    exportable_rate = (exportable / attempts) if attempts else 0.0
    exportable_per_run = (exportable / runs) if runs else 0.0
    supply = (PLAN_TARGET_SAMPLES / exportable_per_run) if exportable_per_run else None

    event_rate = _event_pass_rate(connection, since)
    if event_rate is None:
        cross_delta, cross_status = None, "unavailable"
    else:
        cross_delta, cross_status = pass_rate - event_rate, "ok"

    by_platform = tuple(
        BucketStats(*row) for row in _bucket_rows(connection, "w.platform", since, platform)
    )
    by_family = tuple(
        BucketStats(*row) for row in _bucket_rows(connection, "w.semantic_type", since, platform)
    )
    return ProductivityReport(
        schema_version=SCHEMA_VERSION,
        created_at=created_at,
        since=since,
        platform=platform,
        runs=runs,
        attempts=attempts,
        candidates_per_run=(attempts / runs) if runs else 0.0,
        verified=verified,
        pass_rate=pass_rate,
        exportable=exportable,
        exportable_rate=exportable_rate,
        exportable_per_run=exportable_per_run,
        supply_runs_for_20k=supply,
        plan_estimate_runs=(
            f"{int(PLAN_TARGET_SAMPLES / PLAN_EXPORTABLE_PER_RUN_HIGH)}-"
            f"{int(PLAN_TARGET_SAMPLES / PLAN_EXPORTABLE_PER_RUN_LOW)}"
        ),
        cross_check_delta=cross_delta,
        cross_check_status=cross_status,
        by_platform=by_platform,
        by_family=by_family,
    )


def render_productivity_md(report: ProductivityReport, out_md: Path) -> Path:
    """Render governance/reports/productivity_M-A.md (+ JSON sidecar)."""
    funnel_pending = "pending_gate2"
    lines = [
        f"# 产能报告 {report.schema_version}",
        "",
        f"> 生成时间：{report.created_at}　since：`{report.since or '—'}`　"
        f"平台过滤：`{report.platform or '全部'}`　sha256：`{report.sha256()}`",
        "",
        "## 总览",
        "",
        "| 指标 | 实测值 |",
        "|---|---|",
        f"| run 数 | {report.runs} |",
        f"| 候选数（attempts） | {report.attempts} |",
        f"| 每 run 候选数 | {report.candidates_per_run:.1f} |",
        f"| 验证通过率 | {report.pass_rate:.3f} |",
        f"| best-step 可导出率 | {report.exportable_rate:.3f} |",
        f"| 每 run 可导出条目 | {report.exportable_per_run:.2f} |",
        "",
        "## 通过率漏斗",
        "",
        "| 层级 | 数量 |",
        "|---|---|",
        f"| 候选 | {report.attempts} |",
        f"| verified | {report.verified} |",
        f"| best-step 可导出 | {report.exportable} |",
        f"| 有交付证据 | {funnel_pending} |",
        "",
        "## 供给端校准",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 计划估算（每 run 4–6 条 → 2 万条） | {report.plan_estimate_runs} run |",
        f"| 实测修正（每 run {report.exportable_per_run:.2f} 条 → 2 万条） | "
        f"{('%.0f run' % report.supply_runs_for_20k) if report.supply_runs_for_20k else '—'} |",
        "",
        "## 两口径交叉验证",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 台账通过率 − 事件口径通过率 | "
        f"{('%.3f' % report.cross_check_delta) if report.cross_check_delta is not None else report.cross_check_status} |",
        "",
        "## 分桶（平台）",
        "",
        "| 平台 | run | attempts | verified | exportable |",
        "|---|---|---|---|---|",
    ]
    for b in report.by_platform:
        lines.append(f"| {b.bucket} | {b.runs} | {b.attempts} | {b.verified} | {b.exportable} |")
    lines += [
        "",
        "## 分桶（算子族）",
        "",
        "| 算子族 | run | attempts | verified | exportable |",
        "|---|---|---|---|---|",
    ]
    for b in report.by_family:
        lines.append(f"| {b.bucket} | {b.runs} | {b.attempts} | {b.verified} | {b.exportable} |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = out_md.with_suffix(out_md.suffix + ".json")
    sidecar.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return out_md
