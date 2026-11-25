"""M2.4-T6: stats page cuts on family and digest."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from dataclasses import dataclass

from triton_kernel_agent.experience.format.stats_page import render_stats_page
from tests.format.conftest import FakeCertifiedSample, FakeBirthCell


@dataclass(frozen=True)
class FakeLeak:
    sample_id: str
    key_kind: str
    heldout_ref: str


@dataclass(frozen=True)
class FakeAuditReport:
    leaks: list


def _sample(family, digest, run_id="r1", attempt_id="a1"):
    bc = FakeBirthCell(family=family, operator_signature_digest=digest,
                       run_id=run_id, attempt_id=f"{run_id}:{attempt_id}")
    return FakeCertifiedSample(birth_cell=bc, run_id=run_id,
                               attempt_id=f"{run_id}:{attempt_id}")


def test_stats_cuts_on_family_and_digest():
    samples = [
        _sample("matmul", "dig-a", "r1", "a1"),
        _sample("matmul", "dig-a", "r1", "a2"),
        _sample("matmul", "dig-b", "r2", "a1"),
        _sample("softmax", "dig-c", "r3", "a1"),
    ]
    audit = FakeAuditReport(leaks=[
        FakeLeak("r1:a1", "signature_digest", "dig-a"),
        FakeLeak("r3:a1", "family_only", "softmax"),
    ])

    with tempfile.TemporaryDirectory() as td:
        md_path = render_stats_page(samples, audit, td)
        assert md_path.exists()
        assert md_path.name == "format_stats_v1.md"

        content = md_path.read_text()
        assert "matmul" in content
        assert "softmax" in content
        assert "dig-a" in content
        assert "No leaks detected" not in content  # leaks present

        # JSON sidecar
        json_path = Path(td) / "format_stats_v1.json"
        assert json_path.exists()
        data = json.loads(json_path.read_text())
        assert data["total"] == 4
        assert data["by_family"]["matmul"] == 3
        assert data["by_family"]["softmax"] == 1
        assert data["by_digest"]["dig-a"] == 2
        assert data["by_digest"]["dig-b"] == 1
        assert len(data["leaks"]) == 2
        assert data["leaks"][0]["key_kind"] == "signature_digest"
        assert data["leaks"][1]["key_kind"] == "family_only"

    # Empty samples + no leaks
    @dataclass(frozen=True)
    class EmptyAudit:
        leaks: list = None

        def __post_init__(self):
            object.__setattr__(self, 'leaks', self.leaks or [])

    with tempfile.TemporaryDirectory() as td:
        md_path = render_stats_page([], EmptyAudit(), td)
        content = md_path.read_text()
        assert "Total exported samples: 0" in content
        assert "No leaks detected" in content
