"""Gate-2 mechanical judgement: certify_samples + certify_rate_report.

Three conditions (AND semantics), all from machine-readable data — never the
model's self-reported numbers:

1. ``verified=True`` (experiment_attempts.verified);
2. ``robust_gain``: ``decision_json.noise_aware_comparison.status == "faster"``
   and ``policy_adoption == True`` (the interleaved_mad_v1 policy conclusion);
3. ``delivery``: (a) a later attempt has ``parent_ref == this attempt.id``, or
   (b) a stage="optimization" retrieval event has ``outcome_json.success == True``,
   or (c) a stage="optimization_seed" event has ``outcome_json.adopted == True``.

The ledger (experiment_attempts) is queried directly — the retrieval view does
not project ``parent_ref``, so lineage must come from the raw table.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .models import (
    BirthCell,
    CertifiedSample,
    RejectedSample,
    REASON_ENTRY_NOT_CERTIFIED,
    REASON_GAIN_NOT_ROBUST,
    REASON_MERE_RETRIEVAL,
    REASON_NO_DELIVERY,
    REASON_VERIFIED_MISSING,
)

# Delivery evidence forms (store has no dedicated adoption table).
DELIVERY_PARENT_REF = "parent_ref_referenced"
DELIVERY_BEST_KERNEL = "best_kernel_landed"
DELIVERY_SEED_ADOPTED = "seed_adopted"


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _load_attempts(
    conn: sqlite3.Connection, *, platform: str, since: str
) -> list[dict[str, Any]]:
    """Read attempts joined with their run/workload for platform + family."""
    if not _table_exists(conn, "experiment_attempts"):
        return []
    query = (
        "SELECT a.id, a.run_id, a.parent_ref, a.kernel_code, a.verified,"
        " a.decision_json, a.created_at,"
        " r.session_id AS session_id,"
        " w.platform AS platform, w.semantic_type AS family,"
        " w.contract_json AS contract_json,"
        " w.reference_source AS reference_source"
        " FROM experiment_attempts a"
        " JOIN experiment_runs r ON r.id = a.run_id"
        " JOIN experiment_workloads w ON w.id = r.workload_id"
    )
    clauses: list[str] = []
    params: list[Any] = []
    if platform:
        clauses.append("w.platform = ?")
        params.append(platform)
    if since:
        clauses.append("a.created_at >= ?")
        params.append(since)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY a.created_at, a.id"
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def _robust_gain(decision: dict[str, Any]) -> bool:
    """True only when the noise-aware policy concluded adopt (never self-report)."""
    nac = decision.get("noise_aware_comparison")
    if not isinstance(nac, dict):
        return False
    return nac.get("status") == "faster" and nac.get("policy_adoption") is True


def _delivery_evidence(
    conn: sqlite3.Connection, attempt_id: str, run_id: str
) -> str:
    """Return which delivery form fired, or '' when none did."""
    # (a) referenced by a later attempt via parent_ref (ledger, not the view).
    row = conn.execute(
        "SELECT 1 FROM experiment_attempts WHERE parent_ref = ? LIMIT 1",
        (attempt_id,),
    ).fetchone()
    if row is not None:
        return DELIVERY_PARENT_REF
    if _table_exists(conn, "experience_retrieval_events"):
        # (b) landed as the best kernel of an optimization session: a
        # stage="optimization" event succeeded AND this attempt's measured
        # kernel_ms matches the session's best_time_ms (the best kernel).
        rows = conn.execute(
            "SELECT outcome_json FROM experience_retrieval_events"
            " WHERE stage = 'optimization'"
        ).fetchall()
        best_times = []
        for r in rows:
            try:
                outcome = json.loads(r["outcome_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if outcome.get("success") is True and outcome.get("best_time_ms"):
                best_times.append(float(outcome["best_time_ms"]))
        if best_times and _table_exists(conn, "experiment_measurements"):
            mrows = conn.execute(
                "SELECT kernel_ms FROM experiment_measurements WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchall()
            for m in mrows:
                if any(abs(float(m["kernel_ms"]) - bt) < 1e-9 for bt in best_times):
                    return DELIVERY_BEST_KERNEL
        # (c) adopted as a seed.
        rows = conn.execute(
            "SELECT outcome_json FROM experience_retrieval_events"
            " WHERE stage = 'optimization_seed'"
        ).fetchall()
        for r in rows:
            try:
                outcome = json.loads(r["outcome_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if outcome.get("adopted") is True:
                return DELIVERY_SEED_ADOPTED
    return ""


def _was_retrieved(conn: sqlite3.Connection, attempt_id: str) -> bool:
    """True when a retrieval event referenced this attempt (mere retrieval test)."""
    if not _table_exists(conn, "experience_retrieval_events"):
        return False
    rows = conn.execute(
        "SELECT case_ids_json, seed_ids_json FROM experience_retrieval_events"
    ).fetchall()
    for r in rows:
        for col in ("case_ids_json", "seed_ids_json"):
            try:
                ids = json.loads(r[col] or "[]")
            except (TypeError, json.JSONDecodeError):
                continue
            if attempt_id in ids:
                return True
    return False


def _signature_digest(contract_json: str) -> str:
    try:
        contract = json.loads(contract_json or "{}")
    except (TypeError, json.JSONDecodeError):
        return ""
    sig = contract.get("operator_signature") or {}
    return str(sig.get("digest") or "")


def _gate1_platforms(conn: sqlite3.Connection) -> set[str]:
    """Platforms that have at least one gate-1 certified hw_kb entry.

    Gate 1 is only enforced once the knowledge base has been populated: a
    store that never ran a probe has no entries, and demanding a certified
    entry there would reject every attempt for a gate that was never opened.
    """
    if not _table_exists(conn, "hw_kb_entries"):
        return set()
    rows = conn.execute(
        "SELECT DISTINCT target_platform FROM hw_kb_entries "
        "WHERE certification_state = 'certified'"
    ).fetchall()
    return {str(r[0]) for r in rows}


def _gate1_has_entries(conn: sqlite3.Connection) -> bool:
    if not _table_exists(conn, "hw_kb_entries"):
        return False
    return conn.execute("SELECT 1 FROM hw_kb_entries LIMIT 1").fetchone() is not None


def certify_samples(
    db_path: Path,
    *,
    platform: str = "",
    contract_version: str = "",
    since: str = "",
    require_gate1: bool = False,
) -> tuple[list[CertifiedSample], list[RejectedSample]]:
    """Evaluate every attempt in the ledger against the three gate-2 conditions.

    Returns ``(certified, rejected)``; rejected samples carry a machine-readable
    ``rejection_reason`` and feed the negative pool — nothing is dropped.

    Gate 1 (验真) is chained in front of gate 2: when the store holds hw_kb
    entries (or ``require_gate1`` is set), an attempt whose platform has no
    ``certification_state='certified'`` entry is rejected with
    ``entry_not_certified``.  A store that never ran a probe is unaffected.
    """
    conn = _connect(Path(db_path))
    try:
        attempts = _load_attempts(conn, platform=platform, since=since)
        gate1_active = require_gate1 or _gate1_has_entries(conn)
        gate1_platforms = _gate1_platforms(conn) if gate1_active else set()
        certified: list[CertifiedSample] = []
        rejected: list[RejectedSample] = []
        for row in attempts:
            attempt_id = row["id"]
            birth = BirthCell(
                operator_signature_digest=_signature_digest(row["contract_json"]),
                family=row["family"] or "",
                platform=row["platform"] or "",
                run_id=row["run_id"],
                attempt_id=attempt_id,
                session_id=row["session_id"] or "",
            )
            try:
                decision = json.loads(row["decision_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                decision = {}

            # Gate 1: the mechanism knowledge must be certified first.
            if gate1_active and (row["platform"] or "") not in gate1_platforms:
                rejected.append(RejectedSample(
                    attempt_id, row["run_id"], REASON_ENTRY_NOT_CERTIFIED, birth))
                continue
            # Condition 1: verified.
            if not row["verified"]:
                rejected.append(RejectedSample(
                    attempt_id, row["run_id"], REASON_VERIFIED_MISSING, birth))
                continue
            # Condition 2: robust gain (noise-aware policy, not self-report).
            if not _robust_gain(decision):
                rejected.append(RejectedSample(
                    attempt_id, row["run_id"], REASON_GAIN_NOT_ROBUST, birth))
                continue
            # Condition 3: delivery evidence.
            evidence = _delivery_evidence(conn, attempt_id, row["run_id"])
            if not evidence:
                reason = (REASON_MERE_RETRIEVAL
                          if _was_retrieved(conn, attempt_id)
                          else REASON_NO_DELIVERY)
                rejected.append(RejectedSample(attempt_id, row["run_id"], reason, birth))
                continue
            certified.append(CertifiedSample(
                attempt_id=attempt_id,
                run_id=row["run_id"],
                birth_cell=birth,
                kernel_code=row["kernel_code"] or "",
                decision_snapshot=decision,
                delivery_evidence=evidence,
                reference_source=row["reference_source"] or "",
            ))
        return certified, rejected
    finally:
        conn.close()


def certify_rate_report(
    certified: list[CertifiedSample],
    rejected: list[RejectedSample],
) -> dict[str, Any]:
    """Gate-2 pass rate + rejection-reason distribution, bucketed by platform/family.

    This is the measured fourth layer of the productivity funnel (the M1.5
    ``pending_gate2`` placeholder turns real here).
    """
    total = len(certified) + len(rejected)
    reason_dist: dict[str, int] = {}
    for r in rejected:
        reason_dist[r.rejection_reason] = reason_dist.get(r.rejection_reason, 0) + 1

    def _bucket(samples: list, key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in samples:
            cell = s.birth_cell
            if cell is None:
                continue
            label = getattr(cell, key) or "(unknown)"
            out[label] = out.get(label, 0) + 1
        return dict(sorted(out.items()))

    return {
        "total_attempts": total,
        "certified": len(certified),
        "rejected": len(rejected),
        "pass_rate": (len(certified) / total) if total else 0.0,
        "rejection_reasons": dict(sorted(reason_dist.items())),
        "certified_by_platform": _bucket(certified, "platform"),
        "certified_by_family": _bucket(certified, "family"),
        "rejected_by_platform": _bucket(rejected, "platform"),
    }
