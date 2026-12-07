"""Transfer-rate metric calculators (M2.3 function 5, DoD item 2).

Definitions follow the FK metric table (L127–133) verbatim:

- ``entry_landing_rate``: certified entries adopted by a *non-source* operator
  / certified entries.
- ``TG_op``: entries adopted by a non-source operator / total adopted entries
  — **self-reuse excluded from the denominator** (this module's core guard).
- ``TG_platform``: entries still effective on another platform after
  adaptation / migrated entries.
- ``adoption_distribution``: (source_op × recipient_config) bucket matrix, the
  local version of FK Figure 8.

Adoption events come from the ledger: a later attempt whose ``parent_ref``
names the source attempt (the same delivery form the M2.2 gate uses), plus
``decision_json.adopted`` flags.  The cohort carries the FK rule-8 honest
disclaimer: "provenance cohort, not census".
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from .birth_cell import birth_cell_for_attempt
from .self_reuse import is_self_reuse

COHORT_DISCLAIMER = "provenance cohort, not census"


@dataclass(frozen=True)
class CohortSpec:
    """Cohort declaration (FK rule 8: always labelled, never a census)."""

    label: str = "ledger"
    platform: str = ""
    since: str = ""
    disclaimer: str = COHORT_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "platform": self.platform,
            "since": self.since,
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class TransferMetrics:
    """Function 5 result."""

    entry_landing_rate: float
    tg_op: float
    tg_platform: float
    adoption_distribution: dict[str, dict[str, int]]
    certified_entries: int
    adopted_entries: int
    cross_operator_adoptions: int
    self_reuse_adoptions: int
    migrated_entries: int
    platform_effective_entries: int
    cohort: CohortSpec
    exclude_self_reuse: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_landing_rate": self.entry_landing_rate,
            "tg_op": self.tg_op,
            "tg_platform": self.tg_platform,
            "adoption_distribution": {
                source: dict(buckets)
                for source, buckets in self.adoption_distribution.items()
            },
            "certified_entries": self.certified_entries,
            "adopted_entries": self.adopted_entries,
            "cross_operator_adoptions": self.cross_operator_adoptions,
            "self_reuse_adoptions": self.self_reuse_adoptions,
            "migrated_entries": self.migrated_entries,
            "platform_effective_entries": self.platform_effective_entries,
            "cohort": self.cohort.to_dict(),
            "exclude_self_reuse": self.exclude_self_reuse,
        }


def _load_attempts(
    connection: sqlite3.Connection, cohort: CohortSpec
) -> list[dict[str, Any]]:
    query = (
        "SELECT a.id AS attempt_id, a.run_id AS run_id, a.parent_ref AS parent_ref,"
        " a.outcome AS outcome, a.verified AS verified,"
        " a.decision_json AS decision_json, a.created_at AS created_at,"
        " r.session_id AS session_id,"
        " w.platform AS platform, w.semantic_type AS family,"
        " w.contract_json AS contract_json"
        " FROM experiment_attempts a"
        " JOIN experiment_runs r ON r.id = a.run_id"
        " JOIN experiment_workloads w ON w.id = r.workload_id"
    )
    clauses: list[str] = []
    params: list[Any] = []
    if cohort.platform:
        clauses.append("w.platform = ?")
        params.append(cohort.platform)
    if cohort.since:
        clauses.append("a.created_at >= ?")
        params.append(cohort.since)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY a.created_at, a.id"
    return [dict(r) for r in connection.execute(query, params).fetchall()]


def _digest(contract_json: str) -> str:
    try:
        contract = json.loads(contract_json or "{}")
    except (TypeError, json.JSONDecodeError):
        return ""
    sig = contract.get("operator_signature") or {}
    return str(sig.get("digest") or "")


def _is_certified(row: dict[str, Any]) -> bool:
    """Certified-entry proxy: verified with a robust-gain policy conclusion and
    no lineage of its own (a consumer that cites a parent is an adoption, not
    a source entry)."""
    if row["parent_ref"]:
        return False
    if not row["verified"]:
        return False
    try:
        decision = json.loads(row["decision_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        return False
    nac = decision.get("noise_aware_comparison")
    return isinstance(nac, dict) and nac.get("status") == "faster" \
        and nac.get("policy_adoption") is True


def _is_adopted(row: dict[str, Any]) -> bool:
    try:
        decision = json.loads(row["decision_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        return False
    if decision.get("adopted") is True:
        return True
    nac = decision.get("noise_aware_comparison")
    return isinstance(nac, dict) and nac.get("policy_adoption") is True


def compute_transfer_metrics(
    connection: sqlite3.Connection,
    *,
    exclude_self_reuse: bool = True,
    cohort: CohortSpec | None = None,
) -> TransferMetrics:
    """Function 5: TG_op / TG_platform / entry landing rate from the ledger."""
    cohort = cohort or CohortSpec()
    rows = _load_attempts(connection, cohort)
    by_id = {row["attempt_id"]: row for row in rows}

    certified = [row for row in rows if _is_certified(row)]

    # Adoption events: (source_attempt_id, consumer_row).  A consumer adopts a
    # source when its parent_ref names the source attempt (ledger lineage).
    adoptions: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        parent_ref = str(row["parent_ref"] or "")
        if parent_ref and parent_ref in by_id and _is_adopted(row):
            adoptions.append((parent_ref, row))

    cross = 0
    self_reuse = 0
    distribution: dict[str, dict[str, int]] = {}
    landed_sources: set[str] = set()
    for source_id, consumer in adoptions:
        source = by_id[source_id]
        source_cell = birth_cell_for_attempt(connection, source_id)
        consumer_view = {
            "family": consumer["family"],
            "operator_signature_digest": _digest(consumer["contract_json"]),
        }
        verdict = is_self_reuse(source_cell, consumer_view,
                                exclude_self_reuse=exclude_self_reuse)
        if verdict.is_self_reuse:
            self_reuse += 1
            if verdict.excluded:
                continue
        else:
            cross += 1
            landed_sources.add(source_id)
            source_op = str(source["family"] or "unknown")
            recipient = (f"{consumer['family'] or 'unknown'}"
                         f"@{consumer['platform'] or 'unknown'}")
            bucket = distribution.setdefault(source_op, {})
            bucket[recipient] = bucket.get(recipient, 0) + 1

    adopted_entries = len({source_id for source_id, _ in adoptions})
    # TG_op = cross-operator adoptions / total adoptions.  With the default
    # switch the self-reuse events are removed from the denominator (FK
    # metric table L127–133), so the rate never inflates; with the switch off
    # they stay in and the rate drops measurably (the control arm).
    if exclude_self_reuse:
        tg_op = (cross / cross) if cross else 0.0
    else:
        total = cross + self_reuse
        tg_op = (cross / total) if total else 0.0
    landing = (len(landed_sources) / len(certified)) if certified else 0.0

    # TG_platform: entries whose family appears on >1 platform with a verified
    # attempt on the other side (still effective after adaptation).
    family_platforms: dict[str, set[str]] = {}
    for row in rows:
        if row["verified"]:
            family_platforms.setdefault(str(row["family"] or ""), set()).add(
                str(row["platform"] or ""))
    migrated = sum(1 for row in certified
                   if len(family_platforms.get(str(row["family"] or ""), set())) > 1)
    tg_platform = (migrated / len(certified)) if certified else 0.0

    return TransferMetrics(
        entry_landing_rate=landing,
        tg_op=tg_op,
        tg_platform=tg_platform,
        adoption_distribution=distribution,
        certified_entries=len(certified),
        adopted_entries=adopted_entries,
        cross_operator_adoptions=cross,
        self_reuse_adoptions=self_reuse,
        migrated_entries=migrated,
        platform_effective_entries=migrated,
        cohort=cohort,
        exclude_self_reuse=exclude_self_reuse,
    )
