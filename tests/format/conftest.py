"""Shared fixtures for M2.4 format/reward_service tests."""
from __future__ import annotations

import pytest
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FakeBirthCell:
    operator_signature_digest: str = "abc123"
    family: str = "matmul"
    platform: str = "musa"
    run_id: str = "run-1"
    attempt_id: str = "run-1:a1"
    session_id: str = "sess-1"

    def to_dict(self):
        return {
            "operator_signature_digest": self.operator_signature_digest,
            "family": self.family,
            "platform": self.platform,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class FakeCertifiedSample:
    attempt_id: str = "run-1:a1"
    run_id: str = "run-1"
    birth_cell: FakeBirthCell = field(default_factory=FakeBirthCell)
    kernel_code: str = "# kernel code"
    decision_snapshot: dict = field(default_factory=dict)
    delivery_evidence: str = "parent_ref"
    verified: bool = True


@dataclass(frozen=True)
class FakeContract:
    operator: str = "matmul"
    shape: str = "1024x1024"

    def to_dict(self):
        return {"operator": self.operator, "shape": self.shape}


@pytest.fixture
def birth_cell():
    return FakeBirthCell()


@pytest.fixture
def certified_sample():
    return FakeCertifiedSample()


@pytest.fixture
def contract():
    return FakeContract()
