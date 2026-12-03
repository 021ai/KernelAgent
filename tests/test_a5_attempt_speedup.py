"""A5: ``observe_attempt`` must expose the parent/candidate ``speedup`` ratio.

``render_sft_improvement(strict=True)`` reads ``decision_snapshot["speedup"]``
and silently drops the sample when it is missing, so the ratio has to be part of
the attempt observation rather than recomputed by each consumer.
"""

from __future__ import annotations

import math

import pytest

from triton_kernel_agent.experience.evidence import observe_attempt
from triton_kernel_agent.experience.models import ExperienceRecord


def _record(**overrides):
    payload = {
        "id": "run:0",
        "signature": None,
        "platform": "musa",
        "kernel_backend": "triton",
        "outcome": "improved",
        "kernel_code": "# candidate\n",
        "verified": True,
        "baseline_time_ms": 0.2,
        "kernel_time_ms": 0.1,
    }
    payload.update(overrides)
    return ExperienceRecord(**payload)


def test_speedup_is_parent_over_candidate():
    observation = observe_attempt(_record())
    assert observation["speedup"] == pytest.approx(2.0)
    assert observation["parent_gain_pct"] == pytest.approx(50.0)


def test_speedup_is_none_without_a_usable_parent():
    observation = observe_attempt(_record(baseline_time_ms=None))
    assert observation["speedup"] is None


def test_speedup_is_none_for_non_finite_or_non_positive_timings():
    for bad in (float("inf"), float("nan"), 0.0, -1.0):
        observation = observe_attempt(_record(kernel_time_ms=bad))
        assert observation["speedup"] is None, bad


def test_speedup_is_none_when_the_attempt_is_unverified():
    observation = observe_attempt(_record(verified=False))
    assert observation["speedup"] is None


def test_speedup_uses_the_median_of_paired_samples():
    observation = observe_attempt(_record(
        baseline_time_ms=None, kernel_time_ms=None,
        baseline_samples_ms=(0.4, 0.2, 0.3),
        kernel_samples_ms=(0.1, 0.1, 0.1),
    ))
    assert observation["parent_ms"] == pytest.approx(0.3)
    assert observation["speedup"] == pytest.approx(3.0)


def test_strict_improvement_renderer_accepts_the_observation():
    """The observation must be directly consumable by the SFT renderer."""
    from triton_kernel_agent.experience.format.sft import render_sft_improvement
    from tests.format.conftest import FakeCertifiedSample, FakeContract

    observation = observe_attempt(_record())
    sample = FakeCertifiedSample(decision_snapshot=observation)
    rendered = render_sft_improvement(
        sample, FakeContract(), "# parent\n", "# diagnosis\n", "# best\n",
        strict=True,
    )
    assert rendered is not None
    assert rendered.meta["kind"] == "improvement"