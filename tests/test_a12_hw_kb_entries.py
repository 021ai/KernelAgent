"""A12: gate 1 (验真) must run against the main experience store.

The design doc's symptom was that ``hw_kb_entries`` and ``hw_kb_probe_events``
did not exist in ``.kernelagent/experiences.sqlite3`` at all: ``entry.py`` had
no DDL, ``probe.py`` only created the events table, and the e2e probe wrote to
a throwaway ``hw_kb_probe_events.db``.  These tests pin the three fixes:

1. ``initialize()`` creates both tables with the full column set;
2. ``run_probe()`` defaults to the main store and lands the certification
   state there;
3. ``certify_samples()`` chains gate 1 in front of gate 2.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel_agent.experience import experiment_db  # noqa: E402
from triton_kernel_agent.experience.export.certify import (  # noqa: E402
    certify_samples,
)
from triton_kernel_agent.experience.export.models import (  # noqa: E402
    REASON_ENTRY_NOT_CERTIFIED,
)
from triton_kernel_agent.experience.hw_kb.entry import (  # noqa: E402
    HWKBEntry,
    certified_entry_ids,
    initialize as initialize_entries,
    record_entry,
)
from triton_kernel_agent.experience.hw_kb.probe import run_probe  # noqa: E402

BASE_EXAMPLE = "import torch\n# base:\n# y = x + 1\ny = x * 2\n"

ENTRY_COLUMNS = {
    "entry_id", "mechanism", "applicability_json", "trigger_symptoms",
    "minimal_runnable_example", "known_limitations", "target_platform",
    "sources_json", "certification_state", "probe_evidence",
    "missing_sections_json", "mechanism_dedup_key", "created_at",
}


def _entry(entry_id: str = "e12", *, platform: str = "musa") -> HWKBEntry:
    return HWKBEntry(
        entry_id=entry_id,
        mechanism="vectorized loads",
        applicability={"dtype": "fp16"},
        trigger_symptoms="uncoalesced loads",
        minimal_runnable_example=BASE_EXAMPLE,
        known_limitations="needs 16B alignment",
        target_platform=platform,
        sources=({"class": "official_doc", "ref": "https://docs.example.com"},),
    )


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    return connection


def _columns(db_path: Path, table: str) -> set[str]:
    connection = _connect(db_path)
    try:
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    finally:
        connection.close()


def _tables(db_path: Path) -> set[str]:
    connection = _connect(db_path)
    try:
        return {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        connection.close()


def _seed_attempt(db_path: Path, *, platform: str = "musa") -> str:
    """One verified, robustly-faster, delivered attempt (gate-2 clean).

    ``measurement_policy.compare()`` only reports ``faster`` for a valid
    interleaved AB/BA schedule with 15 samples per side, so the seed carries
    both the schedule and the sample count.
    """
    from triton_kernel_agent.experience import (
        ExperienceRecord,
        OperatorSignature,
        SQLiteExperienceStore,
    )
    from triton_kernel_agent.measurement_policy import BLOCKS, WINDOWS

    schedule = [
        {"block": block, "role": role}
        for block in range(BLOCKS)
        for role in (("parent", "candidate") if block % 2 == 0
                     else ("candidate", "parent"))
    ]
    count = BLOCKS * WINDOWS
    store = SQLiteExperienceStore(db_path)
    signature = OperatorSignature(
        "matmul", dtypes=("float16",), shapes=((64, 64),))
    record = ExperienceRecord(
        id="a1", signature=signature, platform=platform,
        kernel_backend="triton", direction="forward", outcome="improved",
        verified=True, kernel_code="candidate",
        baseline_time_ms=1.0, kernel_time_ms=0.7,
        baseline_samples_ms=(1.0,) * count,
        kernel_samples_ms=(0.7,) * count,
        comparison={
            "adopt": True, "reason": "robust_practical_gain",
            "measurement_schedule": schedule,
        },
        hardware="test-gpu",
    )
    run_id = store.add_online(record, session_id="s1")
    event_id = store.log_retrieval(
        session_id="s1", stage="optimization", signature=signature,
        records=[], seeds=[],
    )
    store.set_retrieval_outcome(
        event_id, {"success": True, "best_time_ms": 0.7})
    return f"{run_id}:a1"


class TestMainStoreHasGateOneTables:
    def test_initialize_creates_both_tables(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        connection = _connect(db)
        try:
            experiment_db.initialize(connection)
        finally:
            connection.close()
        tables = _tables(db)
        assert "hw_kb_entries" in tables
        assert "hw_kb_probe_events" in tables

    def test_entries_table_has_every_dataclass_field(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        connection = _connect(db)
        try:
            experiment_db.initialize(connection)
        finally:
            connection.close()
        assert ENTRY_COLUMNS <= _columns(db, "hw_kb_entries")

    def test_initialize_is_idempotent(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        for _ in range(2):
            connection = _connect(db)
            try:
                experiment_db.initialize(connection)
            finally:
                connection.close()
        assert "hw_kb_entries" in _tables(db)


class TestProbeLandsInTheMainStore:
    def test_probe_defaults_to_the_main_store(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("KERNEL_AGENT_EXPERIENCE_DB", raising=False)
        report = run_probe(
            _entry(), platform_config="musa",
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 15.0,
            },
        )
        assert report.adopt is True
        main = tmp_path / ".kernelagent" / "experiences.sqlite3"
        assert main.exists()
        assert "hw_kb_probe_events" in _tables(main)
        assert "hw_kb_entries" in _tables(main)

    def test_adopted_probe_certifies_the_entry(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        run_probe(
            _entry("adopted"), platform_config="musa", db_path=db,
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 15.0,
            },
        )
        connection = _connect(db)
        try:
            state = connection.execute(
                "SELECT certification_state, probe_evidence FROM hw_kb_entries "
                "WHERE entry_id = 'adopted'"
            ).fetchone()
        finally:
            connection.close()
        assert state["certification_state"] == "certified"
        assert state["probe_evidence"].startswith("probe-adopted-musa-")

    def test_correct_but_not_faster_stays_probed(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        run_probe(
            _entry("slow"), platform_config="musa", db_path=db,
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 0.3,
            },
        )
        connection = _connect(db)
        try:
            state = connection.execute(
                "SELECT certification_state FROM hw_kb_entries "
                "WHERE entry_id = 'slow'"
            ).fetchone()[0]
        finally:
            connection.close()
        assert state == "probed"

    def test_failed_probe_quarantines_the_entry(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        run_probe(
            _entry("broken"), platform_config="musa", db_path=db,
            runner=lambda h, p: {
                "correctness_a": False, "correctness_b": True, "gain_pct": 0.0,
                "error": "output mismatch",
            },
        )
        connection = _connect(db)
        try:
            state = connection.execute(
                "SELECT certification_state FROM hw_kb_entries "
                "WHERE entry_id = 'broken'"
            ).fetchone()[0]
        finally:
            connection.close()
        assert state == "quarantined"

    def test_blocked_probe_still_records_the_entry(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        entry = _entry("no-base")
        entry = HWKBEntry(**{**entry.__dict__, "minimal_runnable_example": "x = 1\n"})
        report = run_probe(entry, platform_config="musa", db_path=db,
                           runner=lambda h, p: {})
        assert report.adopt is False
        connection = _connect(db)
        try:
            state = connection.execute(
                "SELECT certification_state FROM hw_kb_entries "
                "WHERE entry_id = 'no-base'"
            ).fetchone()[0]
        finally:
            connection.close()
        assert state == "quarantined"

    def test_certified_entry_ids_filters_by_platform(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        connection = _connect(db)
        try:
            initialize_entries(connection)
            record_entry(connection, _entry("m1", platform="musa"))
            record_entry(connection, _entry("c1", platform="cuda"))
            connection.execute(
                "UPDATE hw_kb_entries SET certification_state='certified' "
                "WHERE entry_id='m1'"
            )
            connection.commit()
            assert certified_entry_ids(connection) == {"m1"}
            assert certified_entry_ids(connection, platform="cuda") == set()
        finally:
            connection.close()


class TestGateOneChainsIntoCertification:
    def test_attempt_without_a_certified_entry_is_rejected(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        _seed_attempt(db)
        connection = _connect(db)
        try:
            initialize_entries(connection)
            record_entry(connection, _entry("candidate-only"))
            connection.commit()
        finally:
            connection.close()
        certified, rejected = certify_samples(db)
        assert certified == []
        assert [r.rejection_reason for r in rejected] == [
            REASON_ENTRY_NOT_CERTIFIED
        ]

    def test_certified_entry_lets_the_attempt_through(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        attempt_id = _seed_attempt(db)
        connection = _connect(db)
        try:
            initialize_entries(connection)
            record_entry(connection, _entry("certified-one"))
            connection.execute(
                "UPDATE hw_kb_entries SET certification_state='certified'"
            )
            connection.commit()
        finally:
            connection.close()
        certified, rejected = certify_samples(db)
        assert rejected == []
        assert [c.attempt_id for c in certified] == [attempt_id]

    def test_a_store_without_entries_is_not_gated(self, tmp_path):
        # Backwards compatibility: a ledger that never ran a probe must keep
        # certifying exactly as before.
        db = tmp_path / "experiences.sqlite3"
        attempt_id = _seed_attempt(db)
        certified, rejected = certify_samples(db)
        assert rejected == []
        assert [c.attempt_id for c in certified] == [attempt_id]

    def test_require_gate1_forces_the_check(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        _seed_attempt(db)
        certified, rejected = certify_samples(db, require_gate1=True)
        assert certified == []
        assert rejected[0].rejection_reason == REASON_ENTRY_NOT_CERTIFIED

    def test_gate_one_is_platform_scoped(self, tmp_path):
        db = tmp_path / "experiences.sqlite3"
        _seed_attempt(db, platform="musa")
        connection = _connect(db)
        try:
            initialize_entries(connection)
            record_entry(connection, _entry("cuda-only", platform="cuda"))
            connection.execute(
                "UPDATE hw_kb_entries SET certification_state='certified'"
            )
            connection.commit()
        finally:
            connection.close()
        certified, rejected = certify_samples(db)
        assert certified == []
        assert rejected[0].rejection_reason == REASON_ENTRY_NOT_CERTIFIED


class TestProbeFailureSemanticsPreserved:
    def test_no_runner_never_raises(self, tmp_path):
        report = run_probe(_entry(), platform_config="musa",
                           db_path=tmp_path / "xp.sqlite3")
        assert report.adopt is False
        assert "no runner" in report.error

    def test_invalid_entry_still_raises_before_probing(self, tmp_path):
        entry = HWKBEntry(**{**_entry().__dict__, "mechanism": ""})
        with pytest.raises(ValueError, match="probe-stage validation"):
            run_probe(entry, platform_config="musa",
                      db_path=tmp_path / "xp.sqlite3",
                      runner=lambda h, p: {})