"""Shared fixtures: seeded ledger + fake samples for dedup_layering tests."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.experiment_db import initialize, record_bundle


def make_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    initialize(conn)
    return conn


def _contract(digest: str, family: str) -> dict:
    return {"operator_signature": {"digest": digest, "semantic_type": family}}


def seed_bundle(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    family: str = "matmul",
    platform: str = "musa",
    digest: str = "d-src",
    session_id: str = "s1",
    attempts: list[dict] | None = None,
) -> str:
    bundle = {
        "workload": {
            "id": f"w-{run_id}",
            "semantic_type": family,
            "platform": platform,
            "kernel_backend": "triton",
            "contract": _contract(digest, family),
        },
        "run": {
            "id": run_id,
            "model": "m",
            "hardware": "musa",
            "environment": {},
            "provenance": "manual",
            "session_id": session_id,
        },
        "attempts": attempts or [],
    }
    return record_bundle(conn, bundle)


def certified_decision() -> dict:
    return {"noise_aware_comparison": {"status": "faster", "policy_adoption": True}}
