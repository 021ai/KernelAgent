"""M2.1 entry schema tests (design module6 unit test 1).

Six variants each missing one of the five elements (or carrying an illegal
target_platform) are refused at the probe stage with an error naming the
missing element; a complete entry passes; the certify stage additionally
requires a probe_evidence pointer (progressive stages).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.hw_kb.entry import (  # noqa: E402
    HWKBEntry,
    parse_entry,
    validate_entry,
)

BASE = dict(
    entry_id="triton_alignment_hints_128bit_vector",
    mechanism="Use 128-bit aligned vector loads",
    applicability={"hardware": "musa", "dtype": "fp16"},
    trigger_symptoms="uncoalesced loads",
    minimal_runnable_example="x = 1\n",
    known_limitations="needs 16B alignment",
    target_platform="musa",
    sources=({"class": "official_doc", "ref": "https://docs.example.com"},),
)


def _entry(**overrides):
    data = dict(BASE)
    data.update(overrides)
    return HWKBEntry(**data)


class TestMissingElementBlocksProbeStage:
    def test_complete_entry_passes_probe_stage(self):
        assert validate_entry(_entry(), for_stage="probe") == []

    def test_missing_mechanism(self):
        errors = validate_entry(_entry(mechanism=""), for_stage="probe")
        assert any("mechanism" in e for e in errors)

    def test_missing_applicability(self):
        errors = validate_entry(_entry(applicability={}), for_stage="probe")
        assert any("applicability" in e for e in errors)

    def test_missing_trigger_symptoms(self):
        errors = validate_entry(_entry(trigger_symptoms=""), for_stage="probe")
        assert any("trigger_symptoms" in e for e in errors)

    def test_non_compilable_example(self):
        errors = validate_entry(
            _entry(minimal_runnable_example="def f(:"), for_stage="probe"
        )
        assert any("not compilable" in e for e in errors)

    def test_missing_known_limitations(self):
        errors = validate_entry(_entry(known_limitations=""), for_stage="probe")
        assert any("known_limitations" in e for e in errors)

    def test_illegal_target_platform(self):
        errors = validate_entry(_entry(target_platform="cross"), for_stage="probe")
        assert any("target_platform" in e for e in errors)

    def test_missing_sources(self):
        errors = validate_entry(_entry(sources=()), for_stage="probe")
        assert any("sources" in e for e in errors)

    def test_certify_stage_requires_probe_evidence(self):
        errors = validate_entry(_entry(), for_stage="certify")
        assert any("probe_evidence" in e for e in errors)
        ok = validate_entry(
            _entry(probe_evidence="probe-e1-musa-2026-11-22"),
            for_stage="certify",
        )
        assert ok == []

    def test_unknown_stage_rejected(self):
        with pytest.raises(ValueError, match="for_stage"):
            validate_entry(_entry(), for_stage="bogus")


class TestParseEntry:
    def test_markdown_six_sections(self):
        md = """# Triton Alignment Hints 128bit Vector

## Purpose
Use 128-bit aligned vector loads.

## When needed
Uncoalesced loads observed.

## Preconditions
fp16 tensors.

## Minimal runnable example
```python
x = 1
```

## Gotchas
Needs 16B alignment.

## Sources
- https://docs.example.com
- torch.matmul
"""
        entry = parse_entry(md)
        assert entry.entry_id == "triton_alignment_hints_128bit_vector"
        assert entry.missing_sections == ()
        assert "128-bit aligned" in entry.mechanism
        assert entry.minimal_runnable_example == "x = 1"
        assert len(entry.sources) == 2

    def test_markdown_missing_sections_recorded_not_raised(self):
        md = """# Partial Entry

## Purpose
Only a purpose.
"""
        entry = parse_entry(md)
        assert "Gotchas" in entry.missing_sections
        assert "Sources" in entry.missing_sections

    def test_json_roundtrip_and_dedup_key(self):
        entry = _entry()
        parsed = parse_entry(entry.to_dict())
        assert parsed.entry_id == entry.entry_id
        assert parsed.mechanism_dedup_key() == entry.mechanism_dedup_key()
        # Same mechanism on another platform shares the dedup key (D1).
        other = _entry(target_platform="cuda")
        assert other.mechanism_dedup_key() == entry.mechanism_dedup_key()
