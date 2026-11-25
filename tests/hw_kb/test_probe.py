"""M2.1-T1 (design module6 unit test 2): injected fake entries all blocked.

Three classes of fake entries plus one real entry go through ``run_probe``
with a stub runner (CPU fake timing sequences):

  (a) mechanism claims vectorization but the example does not use it
      (A == B source) -> gain ~0, adopt=False;
  (b) mechanism claims 2x speedup but the example depends on parent-session
      state (undefined name; the probe process fails to compile) ->
      correctness_a=False;
  (c) the example is numerically wrong (output mismatch) -> correctness FAIL;
  (d) a real mechanism (stub runner: A significantly faster than B, values
      correct) -> adopt=True.

Probe evidence lands in ``hw_kb_probe_events`` with env_snapshot fields.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.hw_kb.entry import HWKBEntry  # noqa: E402
from triton_kernel_agent.experience.hw_kb.probe import (  # noqa: E402
    build_probe_harness,
    run_probe,
)

BASE_EXAMPLE = """import torch
# base:
# y = x + 1
y = x * 2
"""


def _entry(entry_id, example=BASE_EXAMPLE, mechanism="vectorized loads"):
    return HWKBEntry(
        entry_id=entry_id,
        mechanism=mechanism,
        applicability={"hardware": "musa", "dtype": "fp16"},
        trigger_symptoms="uncoalesced loads",
        minimal_runnable_example=example,
        known_limitations="needs 16B alignment",
        target_platform="musa",
        sources=({"class": "official_doc", "ref": "https://docs.example.com"},),
    )


def _events(db_path):
    connection = sqlite3.connect(str(db_path))
    try:
        return connection.execute(
            "SELECT entry_id, adopt, gain_pct, correctness_a, correctness_b,"
            "       env_snapshot_json, error"
            " FROM hw_kb_probe_events ORDER BY created_at, id"
        ).fetchall()
    finally:
        connection.close()


class TestInjectedFakeEntriesAllBlocked:
    def test_fake_no_gain_blocked(self, tmp_path):
        # (a) A == B source -> gain ~0 -> adopt=False.
        entry = _entry("fake-a")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 0.3,
            },
        )
        assert report.adopt is False
        assert report.correctness_a and report.correctness_b
        assert report.gain_pct < 2.0

    def test_fake_compile_failure_blocked(self, tmp_path):
        # (b) example references an undefined parent-session variable; the
        # probe process fails to compile -> correctness_a=False.
        entry = _entry("fake-b")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
            runner=lambda h, p: {
                "correctness_a": False, "correctness_b": True,
                "gain_pct": 0.0, "error": "NameError: 'session_state'",
            },
        )
        assert report.adopt is False
        assert report.correctness_a is False
        assert "session_state" in report.error

    def test_fake_numeric_mismatch_blocked(self, tmp_path):
        # (c) output mismatch -> correctness FAIL.
        entry = _entry("fake-c")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
            runner=lambda h, p: {
                "correctness_a": False, "correctness_b": False,
                "gain_pct": 0.0, "error": "output mismatch on case 0",
            },
        )
        assert report.adopt is False
        assert report.correctness_b is False

    def test_real_mechanism_adopted(self, tmp_path):
        # (d) real mechanism: A significantly faster than B, values correct.
        entry = _entry("real-d")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 15.0,
            },
        )
        assert report.adopt is True
        assert report.gain_pct >= 2.0

    def test_probe_events_persisted_with_env_snapshot(self, tmp_path):
        db = tmp_path / "xp.sqlite3"
        entry = _entry("real-d")
        run_probe(
            entry, platform_config="musa", db_path=db,
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 15.0,
            },
        )
        rows = _events(db)
        assert len(rows) == 1
        entry_id, adopt, gain, ca, cb, env_json, error = rows[0]
        assert entry_id == "real-d" and adopt == 1 and gain == 15.0
        import json
        env = json.loads(env_json)
        assert env["platform"] == "musa"
        assert "python" in env and "torch" in env

    def test_missing_baseline_blocked_not_fabricated(self, tmp_path):
        entry = _entry("no-base", example="x = 1\n")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
            runner=lambda h, p: {
                "correctness_a": True, "correctness_b": True, "gain_pct": 9.0,
            },
        )
        assert report.adopt is False
        assert "base" in report.error

    def test_no_runner_refuses_to_fabricate(self, tmp_path):
        entry = _entry("no-runner")
        report = run_probe(
            entry, platform_config="musa", db_path=tmp_path / "xp.sqlite3",
        )
        assert report.adopt is False
        assert "no runner" in report.error

    def test_invalid_entry_refused_before_probe(self, tmp_path):
        entry = _entry("invalid", mechanism="")
        with pytest.raises(ValueError, match="probe-stage validation"):
            run_probe(entry, platform_config="musa",
                      db_path=tmp_path / "xp.sqlite3",
                      runner=lambda h, p: {})

    def test_harness_extracts_base_block(self):
        harness = build_probe_harness(_entry("h"))
        assert harness.kernel_b == "y = x + 1"
        assert "base" in harness.kernel_a  # A keeps the example as-is

    def test_base_block_preserves_relative_indentation(self):
        # Regression: an OFF baseline is real Python, so function bodies must
        # keep their indentation.  A blanket lstrip() used to flatten them
        # into an IndentationError at probe time.
        example = (
            "def run():\n"
            "    return _half()\n"
            "\n"
            "# base:\n"
            "# def run():\n"
            "#     return _full()\n"
            "#\n"
            "# def ref():\n"
            "#     return 0\n"
        )
        harness = build_probe_harness(_entry("indent", example=example))
        assert "def run():\n    return _full()\n" in harness.kernel_b
        assert "def ref():\n    return 0" in harness.kernel_b
        compile(harness.kernel_b, "<base>", "exec")
