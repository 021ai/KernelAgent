"""Production export pipeline (A13): ledger -> certified -> SFT/RL JSONL.

The renderers in ``experience/format`` and the gate-2 certifier in
``experience/export/certify`` were only ever called from tests and from the
E0 e2e script, so no production path turned a real experience store into
training data.  This module is that path:

    certify_samples(db) -> render_sft_translation / render_sft_improvement
                        -> render_rl_prompt
                        -> sft_samples.jsonl + rl_prompts.jsonl
                        -> validate_output_files
                        -> check_leakage + purity
                        -> certify_report.json

Everything is a pure function of the store plus the output directory, so the
CLI (``scripts/e2e/export_training_data.py``) stays a thin argument parser.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import HeldoutSpec, Leak, check_leakage, purity
from .certify import certify_rate_report, certify_samples
from .models import CertifiedSample, RejectedSample
from ..format.rl import DEFAULT_GROUP_SIZE, DEFAULT_REWARD_ENDPOINT, render_rl_prompt
from ..format.sft import render_sft_improvement, render_sft_translation
from ..format.validate import validate_output_files

SCHEMA_VERSION = "export_pipeline_v1"

SFT_FILENAME = "sft_samples.jsonl"
RL_FILENAME = "rl_prompts.jsonl"
REPORT_FILENAME = "certify_report.json"

# The M-D gate: at least 90% of exported samples must carry delivery evidence.
MIN_PURITY = 0.9


@dataclass(frozen=True)
class ExportResult:
    """Outcome of one export run; ``ok`` is the acceptance verdict."""

    out_dir: Path
    sft_path: Path
    rl_path: Path
    report_path: Path
    sft_rows: int = 0
    rl_rows: int = 0
    # D1: certified attempts that produced no RL row because no baseline
    # kernel could be resolved.  ``rl_rows + rl_skipped == len(certified_ids)``
    # is the invariant that makes the loss visible instead of silent.
    rl_skipped: int = 0
    # D1: how each emitted RL row obtained its baseline kernel.
    parent_source_dist: dict[str, int] = field(default_factory=dict)
    skipped: list[dict[str, str]] = field(default_factory=list)
    validate_errors: list[str] = field(default_factory=list)
    leaks: list[Leak] = field(default_factory=list)
    purity: float = 0.0
    certify_report: dict[str, Any] = field(default_factory=dict)
    certified_ids: list[str] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)
    signature_digests: list[str] = field(default_factory=list)
    heldout: dict[str, Any] = field(default_factory=dict)
    # D2: whether the export was audited against a non-empty heldout set.
    # ``heldout_declared=False`` means ``leaks`` is meaningless (the checker
    # was a no-op), so ``ok`` must not be trusted.
    heldout_declared: bool = False
    heldout_checked_samples: int = 0

    @property
    def ok(self) -> bool:
        """Acceptance: no validation error, no leak, purity above the gate.

        An empty store is a valid run (empty JSONL, no error) — the purity
        gate only applies once something was actually exported.  A non-empty
        export without a heldout declaration is **not** acceptable: the
        leakage checker would be a no-op, so ``leaks == []`` proves nothing.
        """
        if self.validate_errors or self.leaks:
            return False
        if self.sft_rows == 0 and self.rl_rows == 0:
            return True
        if not self.heldout_declared:
            return False
        return self.purity >= MIN_PURITY

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "out_dir": str(self.out_dir),
            "sft_path": str(self.sft_path),
            "rl_path": str(self.rl_path),
            "report_path": str(self.report_path),
            "sft_rows": self.sft_rows,
            "rl_rows": self.rl_rows,
            "rl_skipped": self.rl_skipped,
            "parent_source_dist": self.parent_source_dist,
            "skipped": self.skipped,
            "validate_errors": self.validate_errors,
            "leaks": [
                {"sample_id": leak.sample_id, "key_kind": leak.key_kind}
                for leak in self.leaks
            ],
            "purity": self.purity,
            "min_purity": MIN_PURITY,
            "certify_report": self.certify_report,
            "certified_ids": self.certified_ids,
            "rejected": self.rejected,
            "signature_digests": self.signature_digests,
            "heldout": self.heldout,
            "heldout_declared": self.heldout_declared,
            "heldout_checked_samples": self.heldout_checked_samples,
            "ok": self.ok,
        }


# --------------------------------------------------------------------------- #
# Store reads
# --------------------------------------------------------------------------- #
def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _load_context(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """Per-attempt rendering context: contract, parent kernel, diagnosis.

    ``certify_samples()`` returns the certified kernel and its birth cell but
    not the two things the renderers condition on (the contract and the parent
    program), so they are read here in one pass.
    """
    if not _table_exists(conn, "experiment_attempts"):
        return {}
    rows = conn.execute(
        "SELECT a.id AS attempt_id, a.parent_ref AS parent_ref,"
        " a.kernel_code AS kernel_code, a.action AS action,"
        " a.decision_json AS decision_json,"
        " r.environment_json AS environment_json,"
        " r.session_id AS session_id,"
        " w.semantic_type AS family,"
        " w.contract_json AS contract_json"
        " FROM experiment_attempts a"
        " JOIN experiment_runs r ON r.id = a.run_id"
        " JOIN experiment_workloads w ON w.id = r.workload_id"
        # D1: the seed fallback needs the session an attempt belongs to, and
        # the ordering makes "first kernel of the session" deterministic.
        " ORDER BY r.session_id, a.created_at, a.id"
    ).fetchall()
    context: dict[str, dict[str, Any]] = {}
    for row in rows:
        try:
            contract = json.loads(row["contract_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            contract = {}
        try:
            decision = json.loads(row["decision_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            decision = {}
        try:
            environment = json.loads(row["environment_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            environment = {}
        context[row["attempt_id"]] = {
            "contract": contract,
            "kernel_code": row["kernel_code"] or "",
            "parent_ref": row["parent_ref"] or "",
            "action": row["action"] or "",
            "decision": decision,
            "environment": environment,
            "session_id": row["session_id"] or "",
            "family": row["family"] or "",
        }
    return context


def _parent_kernel(context: dict[str, dict[str, Any]], entry: dict[str, Any]) -> str:
    """The program the candidate improved on, resolved through ``parent_ref``.

    ``parent_ref`` is a real ledger attempt id (A7); when it is empty or
    dangling the improvement class has no parent to condition on and the
    caller skips it rather than inventing one.
    """
    parent_ref = entry.get("parent_ref") or ""
    if parent_ref and parent_ref in context:
        return context[parent_ref]["kernel_code"]
    return ""


def _session_index(
    context: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], list[str]]:
    """Attempt ids grouped by ``(session_id, family)`` in ledger order.

    ``_load_context`` returns rows ordered by session and creation time, so
    insertion order is the order the attempts were recorded in and the first
    entry of a group is that session's seed program.
    """
    index: dict[tuple[str, str], list[str]] = {}
    for attempt_id, entry in context.items():
        key = (entry.get("session_id") or "", entry.get("family") or "")
        index.setdefault(key, []).append(attempt_id)
    return index


def _seed_kernel(
    context: dict[str, dict[str, Any]],
    entry: dict[str, Any],
    session_index: dict[tuple[str, str], list[str]],
    attempt_id: str = "",
) -> str:
    """The first kernel of the same session+family, as a labelled fallback.

    D1: ``parent_ref`` is empty for half of the ledger because the lineage map
    key collapses to ``r1_w0`` (``opt_manager.py:1087``).  The parent program
    *was* measured — ``decision.parent_ms`` is positive for every affected
    attempt — but its id was never recorded, so it cannot be resolved.  The
    session's seed kernel is the closest program that is still addressable, so
    it is used as an explicit, labelled baseline rather than inventing a
    parent.

    The attempt itself is never returned, and neither is any attempt recorded
    after it: a kernel cannot be its own baseline, and a descendant is not a
    baseline at all.  When nothing precedes the attempt the fallback yields
    ``""`` and the caller skips the row.
    """
    key = (entry.get("session_id") or "", entry.get("family") or "")
    for candidate in session_index.get(key, []):
        if candidate == attempt_id:
            break
        kernel = context.get(candidate, {}).get("kernel_code") or ""
        if kernel:
            return kernel
    return ""


def _diagnosis_summary(entry: dict[str, Any]) -> str:
    """Diagnosis text for the improvement class, from recorded evidence only."""
    decision = entry.get("decision") or {}
    reflection = (entry.get("environment") or {}).get("raw_reflection") or {}
    robust = decision.get("noise_aware_comparison") or {}
    parts = [
        f"action: {entry.get('action') or '(not recorded)'}",
        f"root_cause: {reflection.get('root_cause_diagnosed') or '(not recorded)'}",
        f"fix_applied: {reflection.get('fix_applied') or '(not recorded)'}",
        f"parent_ms: {decision.get('parent_ms')}",
        f"candidate_ms: {decision.get('candidate_ms')}",
        f"gain_pct: {decision.get('parent_gain_pct')}",
        f"speedup: {decision.get('speedup')}",
        f"noise_aware_status: {robust.get('status') or '(not measured)'}",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(body + ("\n" if rows else ""), encoding="utf-8")


def run_export(
    db_path: str | Path,
    out_dir: str | Path,
    *,
    platform: str = "",
    since: str = "",
    require_gate1: bool = False,
    heldout: HeldoutSpec | None = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    reward_endpoint: str = DEFAULT_REWARD_ENDPOINT,
    strict_improvement: bool = True,
) -> ExportResult:
    """Turn one experience store into SFT/RL JSONL plus a certification report.

    ``heldout`` declares the test set the export must not leak into; the
    default is an empty declaration, which makes ``check_leakage`` a no-op
    rather than a silent pass.
    """
    db = Path(db_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sft_path = out / SFT_FILENAME
    rl_path = out / RL_FILENAME
    report_path = out / REPORT_FILENAME

    certified, rejected = certify_samples(
        db, platform=platform, since=since, require_gate1=require_gate1
    )
    report = certify_rate_report(certified, rejected)

    context: dict[str, dict[str, Any]] = {}
    if db.exists():
        conn = _connect(db)
        try:
            context = _load_context(conn)
        finally:
            conn.close()

    sft_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    exported_attempts: set[str] = set()
    parent_source_dist: dict[str, int] = {}
    session_index = _session_index(context)

    for sample in certified:
        entry = context.get(sample.attempt_id, {})
        contract = entry.get("contract") or {}
        # D1: resolve the baseline in two steps and record which one fired, so
        # a fallback baseline is never mistaken for a real lineage edge.
        parent_kernel = _parent_kernel(context, entry)
        parent_source = "parent_ref" if parent_kernel else ""
        if not parent_kernel:
            parent_kernel = _seed_kernel(
                context, entry, session_index, sample.attempt_id
            )
            parent_source = "seed_fallback" if parent_kernel else ""
        reference = sample.reference_source or ""

        # Translation class: PyTorch reference -> the certified kernel.
        row = render_sft_translation(sample, contract, reference)
        if row is not None:
            sft_rows.append(json.loads(row.to_jsonl()))
            exported_attempts.add(sample.attempt_id)
        else:
            skipped.append({
                "attempt_id": sample.attempt_id,
                "reason": "translation_filter",
            })

        # Improvement class: parent + diagnosis -> the certified kernel.
        if parent_kernel:
            row = render_sft_improvement(
                sample,
                contract,
                parent_kernel,
                _diagnosis_summary(entry),
                sample.kernel_code,
                strict=strict_improvement,
            )
            if row is not None:
                sft_rows.append(json.loads(row.to_jsonl()))
                exported_attempts.add(sample.attempt_id)
            else:
                skipped.append({
                    "attempt_id": sample.attempt_id,
                    "reason": "improvement_strict_filter",
                })
        else:
            skipped.append({
                "attempt_id": sample.attempt_id,
                "reason": "improvement_no_parent",
            })

        # RL class: contract + parent kernel, reward computed at runtime.
        # D1: an empty parent cannot be compiled or timed by the reward
        # service, so every rollout would score PENALTY_SPEEDUP_RATIO and the
        # GRPO group advantage would collapse to zero.  Skip the row instead
        # of emitting one that trains on nothing.
        if parent_kernel:
            rl_rows.append(json.loads(render_rl_prompt(
                sample, contract, parent_kernel,
                group_size=group_size, reward_endpoint=reward_endpoint,
                parent_source=parent_source,
            ).to_jsonl()))
            exported_attempts.add(sample.attempt_id)
            parent_source_dist[parent_source] = (
                parent_source_dist.get(parent_source, 0) + 1
            )
        else:
            skipped.append({
                "attempt_id": sample.attempt_id,
                "reason": "rl_no_parent",
            })

    _write_jsonl(sft_path, sft_rows)
    _write_jsonl(rl_path, rl_rows)

    errors = validate_output_files(sft_path, rl_path)
    spec = heldout or HeldoutSpec()
    leaks = check_leakage(certified, spec)
    # D2: an empty spec makes check_leakage a no-op; surface that instead of
    # letting ``leaks == []`` masquerade as "clean".
    heldout_declared = spec.declared
    if not heldout_declared and (sft_rows or rl_rows):
        errors = list(errors) + [
            "heldout_not_declared: leakage audit was a no-op "
            "(pass --heldout-families/--heldout-digests)"
        ]
    # Delivery-verified samples over everything that was certified.  Every
    # exported attempt is certified by construction, so this only drops below
    # 1.0 when a certified attempt produced no row at all.
    pur = purity(len(exported_attempts), len(certified)) if certified else 0.0

    result = ExportResult(
        out_dir=out,
        sft_path=sft_path,
        rl_path=rl_path,
        report_path=report_path,
        sft_rows=len(sft_rows),
        rl_rows=len(rl_rows),
        rl_skipped=sum(1 for s in skipped if s["reason"] == "rl_no_parent"),
        parent_source_dist=dict(sorted(parent_source_dist.items())),
        skipped=skipped,
        validate_errors=errors,
        leaks=leaks,
        purity=pur,
        certify_report=report,
        certified_ids=[s.attempt_id for s in certified],
        rejected=[
            {"attempt_id": r.attempt_id, "reason": r.rejection_reason}
            for r in rejected
        ],
        signature_digests=sorted({
            s.birth_cell.operator_signature_digest for s in certified
        }),
        heldout=spec.to_dict(),
        heldout_declared=heldout_declared,
        heldout_checked_samples=len(certified) if heldout_declared else 0,
    )
    report_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


__all__ = [
    "ExportResult",
    "MIN_PURITY",
    "REPORT_FILENAME",
    "RL_FILENAME",
    "SFT_FILENAME",
    "run_export",
]