"""M1.5-T2 (design unit tests 1 & 2): productivity stats from a seeded ledger.

Seeds a tmp DB via record_bundle (the single atomic entry point) and
asserts candidate counts, pass rates, exportable best-step rate, supply
calibration, retrieval-event cross-check, and --since slicing.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.productivity import cmd_productivity  # noqa: E402
from triton_kernel_agent.experience.experiment_db import (  # noqa: E402
    initialize,
    record_bundle,
)


def _seed_ledger(conn, *, run_created_offset_attempts=0):
    """1 run, 40 attempts (24 verified), 6 exportable (>=2% faster)."""
    attempts = []
    for i in range(40):
        a = {
            "id": f"a{i}",
            "kernel_code": f"k{i}",
            "action": "gen",
            "verified": 1 if i < 24 else 0,
            "outcome": "success",
        }
        if i < 6:
            a["measurements"] = [{
                "case_key": "c0", "baseline_ms": 1.0, "kernel_ms": 0.95,
                "samples_ms": [0.95], "verified": 1,
            }]
        attempts.append(a)
    return record_bundle(conn, {
        "workload": {
            "semantic_type": "matmul", "platform": "musa",
            "kernel_backend": "triton", "contract": {},
        },
        "run": {"model": "m", "hardware": "h"},
        "attempts": attempts,
    })


class TestCountsAndPassRatesFromSeededLedger:
    def test_counts_pass_rates_and_supply(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        initialize(conn)
        _seed_ledger(conn)
        r = cmd_productivity(conn, created_at="2026-11-22T00:00:00Z")
        assert r.attempts == 40
        assert r.runs == 1
        assert r.candidates_per_run == 40.0
        assert r.pass_rate == 0.6
        assert r.exportable == 6
        assert r.exportable_rate == 0.15
        # Supply calibration: 20000 / 6 per run ~ 3334.
        assert r.supply_runs_for_20k is not None
        assert abs(r.supply_runs_for_20k - 20000 / 6) < 1.0
        # Plan estimate sits next to the measured correction.
        assert r.plan_estimate_runs == "3333-5000"
        # Platform / family buckets match the seed.
        assert [(b.bucket, b.attempts) for b in r.by_platform] == [("musa", 40)]
        assert [(b.bucket, b.attempts) for b in r.by_family] == [("matmul", 40)]

    def test_platform_filter(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        initialize(conn)
        _seed_ledger(conn)
        r = cmd_productivity(conn, platform="musa")
        assert r.attempts == 40
        r_none = cmd_productivity(conn, platform="cuda")
        assert r_none.attempts == 0


class TestRetrievalEventCrossCheckAndSinceSlice:
    def _insert_events(self, conn, rows):
        # experience_retrieval_events lives in store.py's schema, not
        # experiment_db.initialize; create it here for the cross-check test.
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experience_retrieval_events (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                signature_json TEXT NOT NULL DEFAULT '{}',
                case_ids_json TEXT NOT NULL,
                seed_ids_json TEXT NOT NULL,
                outcome_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                direction TEXT NOT NULL DEFAULT 'unknown',
                selection_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        for i, (outcome, created) in enumerate(rows):
            conn.execute(
                """INSERT INTO experience_retrieval_events
                   (id, session_id, stage, case_ids_json, seed_ids_json,
                    selection_json, outcome_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (f"e{i}", "s0", "generation", "[]", "[]", "{}",
                 json.dumps(outcome), created),
            )

    def test_cross_check_delta(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        initialize(conn)
        _seed_ledger(conn)
        # 10 generation events: 7 success+verified -> event pass rate 0.7.
        events = [({"success": True, "verified": True}, "2026-11-22T00:00:00Z")] * 7
        events += [({"success": True, "verified": False}, "2026-11-22T00:00:00Z")] * 3
        self._insert_events(conn, events)
        r = cmd_productivity(conn)
        assert r.cross_check_status == "ok"
        # ledger 0.6 - event 0.7 = -0.1
        assert abs(r.cross_check_delta - (0.6 - 0.7)) < 1e-9

    def test_empty_events_marked_unavailable(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        initialize(conn)
        _seed_ledger(conn)
        r = cmd_productivity(conn)
        assert r.cross_check_status == "unavailable"
        assert r.cross_check_delta is None

    def test_since_slice_excludes_old_runs(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        initialize(conn)
        _seed_ledger(conn)
        # Backdate the seeded run, then slice it out.
        conn.execute(
            "UPDATE experiment_runs SET created_at = ? WHERE id IN "
            "(SELECT id FROM experiment_runs)",
            ("2026-01-01T00:00:00Z",),
        )
        r = cmd_productivity(conn, since="2026-11-01T00:00:00Z")
        assert r.runs == 0
        assert r.attempts == 0
        r_all = cmd_productivity(conn, since="2025-01-01T00:00:00Z")
        assert r_all.attempts == 40
