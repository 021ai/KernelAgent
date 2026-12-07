"""Birth-cell recording and provenance attachment (M2.3 function 4).

The birth cell is read from the *ledger* (``experiment_attempts`` joined with
runs/workloads) — the retrieval view does not project ``parent_ref`` or the
contract, so lineage must come from the raw tables (module-7 §1 evidence).
When an attempt has no direct row, the fallback follows FK rule 6: the
earliest run of the same operator family.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from ..export.models import BirthCell


def _signature_digest(contract_json: str) -> str:
    try:
        contract = json.loads(contract_json or "{}")
    except (TypeError, json.JSONDecodeError):
        return ""
    sig = contract.get("operator_signature") or {}
    return str(sig.get("digest") or "")


def _row_to_birth_cell(row: sqlite3.Row) -> BirthCell:
    return BirthCell(
        operator_signature_digest=_signature_digest(row["contract_json"]),
        family=str(row["family"] or ""),
        platform=str(row["platform"] or ""),
        run_id=str(row["run_id"] or ""),
        attempt_id=str(row["attempt_id"] or ""),
        session_id=str(row["session_id"] or ""),
    )


_ATTEMPT_QUERY = (
    "SELECT a.id AS attempt_id, a.run_id AS run_id, a.created_at AS created_at,"
    " r.session_id AS session_id,"
    " w.platform AS platform, w.semantic_type AS family,"
    " w.contract_json AS contract_json"
    " FROM experiment_attempts a"
    " JOIN experiment_runs r ON r.id = a.run_id"
    " JOIN experiment_workloads w ON w.id = r.workload_id"
)


def birth_cell_for_attempt(
    connection: sqlite3.Connection,
    attempt_id: str,
    *,
    allow_family_fallback: bool = True,
) -> BirthCell | None:
    """Function 4: birth cell for one attempt, straight from the ledger.

    Fallback (FK rule 6): when the attempt has no direct row, use the earliest
    run of the same family — but the family must be derivable, so the fallback
    only fires when the attempt id is unknown yet a family-scoped earliest run
    exists.  Returns ``None`` when nothing can be established.
    """
    row = connection.execute(
        _ATTEMPT_QUERY + " WHERE a.id = ?", (attempt_id,)
    ).fetchone()
    if row is not None:
        return _row_to_birth_cell(row)
    if not allow_family_fallback:
        return None
    # FK rule 6 fallback: the attempt id may name a run-local id or a family.
    # Try run-local ("<run_id>:<local>") first, then family earliest run.
    run_id, _, _ = attempt_id.partition(":")
    if run_id:
        row = connection.execute(
            _ATTEMPT_QUERY + " WHERE a.run_id = ? ORDER BY a.created_at, a.id LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is not None:
            return _row_to_birth_cell(row)
    row = connection.execute(
        _ATTEMPT_QUERY + " WHERE w.semantic_type = ?"
        " ORDER BY a.created_at, a.id LIMIT 1",
        (attempt_id,),
    ).fetchone()
    if row is not None:
        return _row_to_birth_cell(row)
    return None


def attach_birth_cell(sample: Any, cell: BirthCell) -> Any:
    """Attach provenance to an export sample (returns the updated sample).

    CertifiedSample is frozen, so ``dataclasses.replace`` is used; dicts are
    copied with the ``birth_cell`` key set.
    """
    from dataclasses import replace, is_dataclass

    if is_dataclass(sample):
        return replace(sample, birth_cell=cell)
    if isinstance(sample, dict):
        updated = dict(sample)
        updated["birth_cell"] = cell
        return updated
    raise TypeError("sample must be a dataclass or dict")


def birth_cells_for_bundle(
    connection: sqlite3.Connection, run_id: str
) -> dict[str, BirthCell]:
    """Batch variant: birth cells for every attempt of one run/bundle."""
    rows = connection.execute(
        _ATTEMPT_QUERY + " WHERE a.run_id = ? ORDER BY a.created_at, a.id",
        (run_id,),
    ).fetchall()
    return {str(row["attempt_id"]): _row_to_birth_cell(row) for row in rows}
