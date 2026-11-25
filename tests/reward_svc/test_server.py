"""M2.4-T4: reward server reuses interleaved_pair semantics + parity."""
from __future__ import annotations

from reward_service.server import (
    RewardRequest,
    handle_reward_request,
    PENALTY_SPEEDUP_RATIO,
)


def _fake_measure(kernel_dict):
    """Fake measure: parent=10ms, candidate=5ms → 100% gain.

    interleaved_pair calls measure 10 times (5 blocks × 2 roles).
    Each call must return samples_ms with length == WINDOWS (3).
    """
    ms = 10.0 if "parent" in kernel_dict.get("kernel", "") else 5.0
    return {
        "samples_ms": [ms] * 3,  # WINDOWS = 3
        "case_measurements": [
            {"case_key": "c1", "inputs": "x", "samples_ms": [ms] * 3, "time_ms": ms}
        ],
    }


def _fake_verify(kernel, cases):
    return {"verified": True, "validator_used": "static_guard"}


def test_reward_reuses_interleaved_policy_and_parity():
    request = RewardRequest(
        candidate_kernel="# candidate kernel",
        parent_kernel="# parent kernel",
        case_suite=[{"case_key": "c1", "inputs": "x"}],
        contract_digest="abc123",
    )

    audit_log = []
    result = handle_reward_request(
        request,
        measure_fn=_fake_measure,
        verify_fn=_fake_verify,
        audit_log=audit_log,
    )

    # Parity with interleaved_pair: candidate 5ms vs parent 10ms → 100% gain
    assert result.verified is True
    assert result.adopt is True  # 100% gain >> MIN_GAIN_PCT=2.0
    assert result.speedup_ratio > 1.0
    assert result.timing_method == "interleaved_mad_v1"
    assert result.validator_used == "static_guard"
    assert result.penalty is False
    assert result.audit_id != ""

    # Audit log recorded
    assert len(audit_log) == 1
    assert audit_log[0]["audit_id"] == result.audit_id

    # Idempotency: same request → cached result
    result2 = handle_reward_request(
        request,
        measure_fn=_fake_measure,
        verify_fn=_fake_verify,
        audit_log=audit_log,
    )
    assert result2.audit_id == result.audit_id
    assert result2.speedup_ratio == result.speedup_ratio
    assert len(audit_log) == 1  # no new entry


def test_penalty_on_verify_failure():
    request = RewardRequest(
        candidate_kernel="# bad kernel",
        parent_kernel="# parent kernel",
        case_suite=[{"case_key": "c1", "inputs": "x"}],
        contract_digest="abc123",
    )

    def fail_verify(kernel, cases):
        return {"verified": False, "validator_used:": "static_guard"}

    result = handle_reward_request(
        request,
        measure_fn=_fake_measure,
        verify_fn=fail_verify,
    )
    assert result.penalty is True
    assert result.speedup_ratio == PENALTY_SPEEDUP_RATIO
    assert result.verified is False
    assert "verification_failed" in result.error


def test_penalty_on_timing_error():
    request = RewardRequest(
        candidate_kernel="# candidate",
        parent_kernel="# parent",
        case_suite=[{"case_key": "c1", "inputs": "x"}],
        contract_digest="abc123",
    )

    def bad_measure(kernel_dict):
        raise RuntimeError("GPU exploded")

    result = handle_reward_request(
        request,
        measure_fn=bad_measure,
        verify_fn=_fake_verify,
    )
    assert result.penalty is True
    assert result.speedup_ratio == PENALTY_SPEEDUP_RATIO
    assert "timing_error" in result.error


def test_penalty_on_no_measure_fn():
    request = RewardRequest(
        candidate_kernel="# candidate",
        parent_kernel="# parent",
        case_suite=[{"case_key": "c1", "inputs": "x"}],
        contract_digest="abc123",
    )
    result = handle_reward_request(
        request,
        measure_fn=None,
        verify_fn=_fake_verify,
    )
    assert result.penalty is True
    assert "no_measure_fn" in result.error
