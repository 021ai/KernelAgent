"""Independent probe task for hw_kb entry certification (L1 gate).

The probe measures the *mechanism delta*, not absolute performance: an A/B
harness where A is the mechanism ON (the entry's minimal runnable example)
and B is the mechanism OFF baseline (a ``# base:`` block inside the
example).  Independence is three-fold:

1. process independence - the real runner executes in a spawn subprocess
   (same conclusion as the M1.2 fork fix);
2. session independence - the probe reads only entry artifacts, never the
   originating optimization session's intermediate state;
3. measurement independence - A/B timings go through
   ``measurement_policy.interleaved_pair`` semantics (MIN_GAIN_PCT=2.0),
   initiated by the probe itself.

``runner`` is the injection point: a real-machine runner (spawn subprocess
+ interleaved pair) or a CPU stub for tests.  Probe failures never raise;
they return ``ProbeReport(correctness_a=False, ...)`` because failure is a
legitimate certification outcome (it routes the entry to quarantined).
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .entry import HWKBEntry, validate_entry

SCHEMA_VERSION = "hw_kb_probe_v1"

# Adopt threshold, aligned with measurement_policy.MIN_GAIN_PCT.
MIN_GAIN_PCT = 2.0

PROBE_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS hw_kb_probe_events (
    id TEXT PRIMARY KEY,
    entry_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    adopt INTEGER NOT NULL,
    gain_pct REAL NOT NULL,
    correctness_a INTEGER NOT NULL,
    correctness_b INTEGER NOT NULL,
    env_snapshot_json TEXT NOT NULL DEFAULT '{}',
    artifacts_dir TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


class ProbeBlocked(RuntimeError):
    """The harness cannot be built (e.g. no OFF baseline available)."""


@dataclass(frozen=True)
class ProbeHarness:
    entry_id: str
    kernel_a: str  # mechanism ON: the example as-is
    kernel_b: str  # mechanism OFF: the ``# base:`` block
    case_inputs: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProbeReport:
    entry_id: str
    platform: str
    correctness_a: bool
    correctness_b: bool
    gain_pct: float
    adopt: bool
    env_snapshot: dict[str, Any] = field(default_factory=dict)
    artifacts_dir: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "entry_id": self.entry_id,
            "platform": self.platform,
            "correctness_a": self.correctness_a,
            "correctness_b": self.correctness_b,
            "gain_pct": self.gain_pct,
            "adopt": self.adopt,
            "env_snapshot": self.env_snapshot,
            "artifacts_dir": self.artifacts_dir,
            "error": self.error,
        }


def build_probe_harness(entry: HWKBEntry) -> ProbeHarness:
    """Build the A/B harness from the entry's minimal runnable example.

    A is the example as-is (mechanism ON).  B is the ``# base:`` comment
    block inside the example (mechanism OFF).  Without a base block we do
    not fabricate a baseline - we raise ProbeBlocked and the entry stays in
    candidate with ``probe_blocked_missing_baseline``.
    """
    example = entry.minimal_runnable_example
    match = re.search(
        r"#\s*base:\s*\n((?:[ \t]*#.*\n?)+)", example
    )
    if not match:
        raise ProbeBlocked(
            f"entry {entry.entry_id!r}: no '# base:' block in the minimal "
            "runnable example; refusing to fabricate an OFF baseline"
        )
    base_lines = []
    for line in match.group(1).splitlines():
        content = line.strip()
        if not content.startswith("#"):
            continue
        # Drop the comment marker plus at most one separating space so the
        # original relative indentation of the OFF baseline survives; a
        # blanket lstrip() would flatten every function body and make the
        # baseline uncompilable.
        body = content[1:]
        if body.startswith(" "):
            body = body[1:]
        base_lines.append(body)
    kernel_b = "\n".join(base_lines).strip()
    if not kernel_b:
        raise ProbeBlocked(
            f"entry {entry.entry_id!r}: empty '# base:' block"
        )
    return ProbeHarness(
        entry_id=entry.entry_id,
        kernel_a=example,
        kernel_b=kernel_b,
    )


def _env_snapshot(platform: str) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "platform": platform,
        "python": sys.version.split()[0],
    }
    try:
        import torch
        snapshot["torch"] = torch.__version__
    except ImportError:
        snapshot["torch"] = "unavailable"
    return snapshot


def _record_probe_event(
    db_path: Path, report: ProbeReport, *, created_at: str
) -> str:
    """Persist the probe evidence pointer; returns the event id."""
    event_id = f"probe-{report.entry_id}-{report.platform}-{created_at}"
    connection = sqlite3.connect(str(db_path))
    try:
        connection.executescript(PROBE_EVENTS_DDL)
        connection.execute(
            """INSERT OR REPLACE INTO hw_kb_probe_events
               (id, entry_id, platform, adopt, gain_pct, correctness_a,
                correctness_b, env_snapshot_json, artifacts_dir, error,
                created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id, report.entry_id, report.platform,
                int(report.adopt), report.gain_pct,
                int(report.correctness_a), int(report.correctness_b),
                json.dumps(report.env_snapshot, sort_keys=True),
                report.artifacts_dir, report.error, created_at,
            ),
        )
        connection.commit()
    finally:
        connection.close()
    return event_id


def run_probe(
    entry: HWKBEntry,
    *,
    platform_config: Any,
    db_path: "Path | None" = None,
    out_dir: "Path | None" = None,
    runner: "Callable[[ProbeHarness, str], dict[str, Any]] | None" = None,
    created_at: str = "",
) -> ProbeReport:
    """Run the independent A/B probe for one entry.

    ``platform_config`` carries the target platform; only its
    ``platform_id``/``platform`` attribute (or a plain string) is read, so
    the probe stays session-independent.  ``runner`` is the injection
    point: it receives the harness and the platform id and returns
    ``{"correctness_a": bool, "correctness_b": bool, "gain_pct": float,
    "error": str}``.  With ``runner=None`` the probe refuses to fabricate
    measurements and reports an error (a no-measurement probe is never a
    certification basis).
    """
    platform = getattr(
        platform_config, "platform_id", None
    ) or getattr(platform_config, "platform", None) or str(platform_config)

    errors = validate_entry(entry, for_stage="probe")
    if errors:
        raise ValueError(
            f"entry {entry.entry_id!r} failed probe-stage validation: "
            + "; ".join(errors)
        )

    created = created_at or datetime.now(timezone.utc).isoformat()
    artifacts = str(out_dir) if out_dir is not None else ""

    try:
        harness = build_probe_harness(entry)
    except ProbeBlocked as exc:
        report = ProbeReport(
            entry_id=entry.entry_id, platform=platform,
            correctness_a=False, correctness_b=False,
            gain_pct=0.0, adopt=False,
            env_snapshot=_env_snapshot(platform),
            artifacts_dir=artifacts, error=str(exc),
        )
        if db_path is not None:
            _record_probe_event(Path(db_path), report, created_at=created)
        return report

    if runner is None:
        report = ProbeReport(
            entry_id=entry.entry_id, platform=platform,
            correctness_a=False, correctness_b=False,
            gain_pct=0.0, adopt=False,
            env_snapshot=_env_snapshot(platform),
            artifacts_dir=artifacts,
            error="no runner injected; refusing to fabricate measurements",
        )
        if db_path is not None:
            _record_probe_event(Path(db_path), report, created_at=created)
        return report

    outcome = runner(harness, platform)
    correctness_a = bool(outcome.get("correctness_a", False))
    correctness_b = bool(outcome.get("correctness_b", False))
    gain_pct = float(outcome.get("gain_pct", 0.0))
    error = str(outcome.get("error", ""))
    # Adoption requires both sides correct and a robust practical gain.
    adopt = correctness_a and correctness_b and gain_pct >= MIN_GAIN_PCT
    report = ProbeReport(
        entry_id=entry.entry_id, platform=platform,
        correctness_a=correctness_a, correctness_b=correctness_b,
        gain_pct=gain_pct, adopt=adopt,
        env_snapshot=_env_snapshot(platform),
        artifacts_dir=artifacts, error=error,
    )
    if db_path is not None:
        _record_probe_event(Path(db_path), report, created_at=created)
    return report
