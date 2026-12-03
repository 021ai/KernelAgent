"""A11: the PyTorch reference must reach the ledger, not just its digest.

``render_sft_translation`` needs the reference *text* as the ``input`` side of
a sample.  The ledger used to keep only ``reference_source_digest``, which
cannot be rendered back, so the translation class had no data source.
"""

import sqlite3

import pytest

from triton_kernel_agent.experience import (
    ExperienceRecord,
    OperatorSignature,
    SQLiteExperienceStore,
    reference_source_from_problem,
)
from triton_kernel_agent.experience.experiment_db import initialize

PROBLEM = '''"""Elementwise add."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, a, b):
        return a + b


def get_inputs():
    return [torch.randn(128, 128, device="cuda"), torch.randn(128, 128, device="cuda")]
'''


def _store(tmp_path):
    return SQLiteExperienceStore(tmp_path / "memory.sqlite3")


def _record(**overrides):
    payload = dict(
        signature=OperatorSignature("elementwise", dtypes=("float32",),
                                    shapes=((128, 128),)),
        platform="musa", kernel_backend="musa", direction="forward",
        outcome="improved", verified=True, kernel_code="candidate",
        baseline_time_ms=1.0, kernel_time_ms=0.5,
        baseline_samples_ms=(1.0, 1.0, 1.0),
        kernel_samples_ms=(0.5, 0.5, 0.5),
        hardware="test-gpu",
    )
    payload.update(overrides)
    return ExperienceRecord(**payload)


def test_reference_source_is_extracted_from_the_problem_text():
    assert "class Model" in reference_source_from_problem(PROBLEM)
    assert "get_inputs" in reference_source_from_problem(PROBLEM)


def test_reference_source_prefers_the_declared_describe2_block():
    text = (
        "Some application prose that is not the reference.\n\n"
        "## Describe2\n\n```python\nclass Model:\n    pass\n```\n\n"
        "## Notes\n\nmore prose\n"
    )
    extracted = reference_source_from_problem(text)
    assert extracted.strip() == "class Model:\n    pass"


def test_reference_source_is_empty_for_empty_input():
    assert reference_source_from_problem("") == ""


def test_record_run_persists_the_reference_source(tmp_path):
    store = _store(tmp_path)
    store.add_online(_record(reference_source=PROBLEM), session_id="s1")
    with store._connect() as connection:
        row = connection.execute(
            "SELECT reference_source FROM experiment_workloads").fetchone()
    assert row["reference_source"] == PROBLEM


def test_workload_without_a_reference_stays_empty(tmp_path):
    store = _store(tmp_path)
    store.add_online(_record(), session_id="s1")
    with store._connect() as connection:
        row = connection.execute(
            "SELECT reference_source FROM experiment_workloads").fetchone()
    assert row["reference_source"] == ""


def test_a_later_run_backfills_an_empty_reference(tmp_path):
    """``INSERT OR IGNORE`` keeps the first row, so the empty case needs an update."""
    store = _store(tmp_path)
    store.add_online(_record(), session_id="s1")
    store.add_online(_record(reference_source=PROBLEM), session_id="s1")
    with store._connect() as connection:
        row = connection.execute(
            "SELECT reference_source FROM experiment_workloads").fetchone()
    assert row["reference_source"] == PROBLEM


def test_a_different_reference_never_overwrites_the_first(tmp_path):
    store = _store(tmp_path)
    store.add_online(_record(reference_source=PROBLEM), session_id="s1")
    store.add_online(_record(reference_source="class Model:\n    pass\n"),
                     session_id="s1")
    with store._connect() as connection:
        row = connection.execute(
            "SELECT reference_source FROM experiment_workloads").fetchone()
    assert row["reference_source"] == PROBLEM


def test_initialize_migrates_a_store_without_the_column(tmp_path):
    """A pre-A11 database must gain the column instead of failing every insert."""
    db = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(str(db))
    connection.execute(
        "CREATE TABLE experiment_workloads ("
        " id TEXT PRIMARY KEY, semantic_type TEXT NOT NULL, platform TEXT NOT NULL,"
        " kernel_backend TEXT NOT NULL, contract_json TEXT NOT NULL,"
        " created_at TEXT NOT NULL)"
    )
    connection.commit()
    initialize(connection)
    columns = {row[1] for row in connection.execute(
        "PRAGMA table_info(experiment_workloads)").fetchall()}
    connection.close()
    assert "reference_source" in columns


def test_initialize_is_idempotent(tmp_path):
    db = tmp_path / "twice.sqlite3"
    connection = sqlite3.connect(str(db))
    initialize(connection)
    initialize(connection)
    columns = [row[1] for row in connection.execute(
        "PRAGMA table_info(experiment_workloads)").fetchall()]
    connection.close()
    assert columns.count("reference_source") == 1


def test_certified_sample_carries_the_reference_source(tmp_path):
    from triton_kernel_agent.experience.export.certify import certify_samples
    store = _store(tmp_path)
    store.add_online(_record(reference_source=PROBLEM), session_id="s1")
    certified, _ = certify_samples(store.path)
    # Gate 2 may reject the sample; the reference must still be reachable from
    # the workload row that the export pipeline reads.
    with store._connect() as connection:
        row = connection.execute(
            "SELECT reference_source FROM experiment_workloads").fetchone()
    assert row["reference_source"] == PROBLEM
    for sample in certified:
        assert sample.reference_source == PROBLEM


def test_render_sft_translation_gets_a_non_empty_input(tmp_path):
    from triton_kernel_agent.experience.export.certify import certify_samples
    from triton_kernel_agent.experience.export.models import BirthCell, CertifiedSample
    from triton_kernel_agent.experience.format.sft import render_sft_translation

    store = _store(tmp_path)
    store.add_online(_record(reference_source=PROBLEM), session_id="s1")
    certified, _ = certify_samples(store.path)
    sample = certified[0] if certified else CertifiedSample(
        attempt_id="a1", run_id="r1",
        birth_cell=BirthCell("d", "elementwise", "musa", "r1", "a1"),
        kernel_code="candidate", reference_source=PROBLEM,
    )
    rendered = render_sft_translation(sample, {"operator_signature": {}},
                                      sample.reference_source)
    assert rendered is not None
    assert len(rendered.input) > 0
    assert "class Model" in rendered.input