"""Unit test 4: birth cell from the ledger + FK rule-6 family fallback."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.dedup_layering.birth_cell import (
    attach_birth_cell,
    birth_cell_for_attempt,
    birth_cells_for_bundle,
)

from .conftest import make_connection, seed_bundle


def test_birth_cell_from_ledger_and_fallback():
    conn = make_connection()
    seed_bundle(
        conn,
        run_id="run-a",
        family="matmul",
        platform="musa",
        digest="d-mm",
        session_id="sess-1",
        attempts=[
            {"id": "a1", "kernel_code": "k1", "action": "gen",
             "outcome": "success", "verified": True},
            {"id": "a2", "kernel_code": "k2", "action": "tune",
             "outcome": "success", "verified": False},
        ],
    )
    seed_bundle(
        conn,
        run_id="run-b",
        family="softmax",
        platform="musa",
        digest="d-sm",
        attempts=[
            {"id": "b1", "kernel_code": "k3", "action": "gen",
             "outcome": "success", "verified": True},
        ],
    )

    # Direct ledger read: all five mandatory fields + session_id.
    cell = birth_cell_for_attempt(conn, "run-a:a1")
    assert cell is not None
    assert cell.attempt_id == "run-a:a1"
    assert cell.run_id == "run-a"
    assert cell.family == "matmul"
    assert cell.platform == "musa"
    assert cell.operator_signature_digest == "d-mm"
    assert cell.session_id == "sess-1"

    # Batch variant covers every attempt of the run.
    cells = birth_cells_for_bundle(conn, "run-a")
    assert set(cells) == {"run-a:a1", "run-a:a2"}
    assert cells["run-a:a2"].family == "matmul"

    # FK rule-6 fallback: unknown attempt id naming a family → earliest run of
    # that family.
    fallback = birth_cell_for_attempt(conn, "softmax")
    assert fallback is not None
    assert fallback.run_id == "run-b"
    assert fallback.family == "softmax"

    # Fallback can be switched off; unknown ids then yield None.
    assert birth_cell_for_attempt(conn, "softmax",
                                  allow_family_fallback=False) is None
    assert birth_cell_for_attempt(conn, "nonexistent",
                                  allow_family_fallback=False) is None

    # attach_birth_cell works on dicts without mutating the original.
    sample = {"attempt_id": "run-a:a1"}
    attached = attach_birth_cell(sample, cell)
    assert attached["birth_cell"] is cell
    assert "birth_cell" not in sample
