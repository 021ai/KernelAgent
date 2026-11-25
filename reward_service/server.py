"""Reward microservice server (M2.4 F4).

Independent timing microservice that reuses measurement_policy.interleaved_pair
for reward evaluation. Decoupled from training frameworks (R8 mitigation).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

SCHEMA_VERSION = "reward_service_v1"

# Penalty value returned on timeout / case failure (never raises).
PENALTY_SPEEDUP_RATIO = 0.0


@dataclass(frozen=True)
class RewardRequest:
    """Single reward evaluation request."""

    candidate_kernel: str
    parent_kernel: str
    case_suite: list[dict[str, Any]]  # list of {case_key, inputs}
    contract_digest: str
    direction: str = "maximize"  # maximize speedup


@dataclass(frozen=True)
class RewardResult:
    """Structured reward result."""

    speedup_ratio: float
    verified: bool
    adopt: bool
    timing_method: str
    validator_used: str
    audit_id: str
    penalty: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "speedup_ratio": self.speedup_ratio,
            "verified": self.verified,
            "adopt": self.adopt,
            "timing_method": self.timing_method,
            "validator_used": self.validator_used,
            "audit_id": self.audit_id,
            "penalty": self.penalty,
            "error": self.error,
        }


def _make_audit_id(request: RewardRequest) -> str:
    """Deterministic audit id from request content (idempotency key)."""
    payload = json.dumps(
        {
            "candidate": request.candidate_kernel[:200],
            "parent": request.parent_kernel[:200],
            "digest": request.contract_digest,
            "cases": len(request.case_suite),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def handle_reward_request(
    request: RewardRequest,
    *,
    measure_fn: Callable | None = None,
    verify_fn: Callable | None = None,
    audit_log: list[dict[str, Any]] | None = None,
) -> RewardResult:
    """Handle one reward request.

    Reuses measurement_policy.interleaved_pair semantics via injected
    measure_fn (same pairing + MAD envelope + MIN_GAIN_PCT).
    verify_fn: sandbox verification (runner static guards).
    audit_log: optional list to append audit rows (idempotency).

    Never raises on timeout/case failure — returns structured penalty.
    """
    audit_id = _make_audit_id(request)

    # Idempotency: check audit_log for duplicate
    if audit_log is not None:
        for row in audit_log:
            if row.get("audit_id") == audit_id:
                cached = row.get("result", {})
                return RewardResult(
                    speedup_ratio=cached.get("speedup_ratio", PENALTY_SPEEDUP_RATIO),
                    verified=cached.get("verified", False),
                    adopt=cached.get("adopt", False),
                    timing_method=cached.get("timing_method", "cached"),
                    validator_used=cached.get("validator_used", ""),
                    audit_id=audit_id,
                )

    # Verification
    verified = False
    validator_used = ""
    if verify_fn is not None:
        try:
            vresult = verify_fn(request.candidate_kernel, request.case_suite)
            verified = bool(vresult.get("verified", False)) if isinstance(vresult, dict) else bool(vresult)
            validator_used = vresult.get("validator_used", "unknown") if isinstance(vresult, dict) else "custom"
        except Exception as exc:
            return _penalty_result(audit_id, f"verify_error: {exc}", audit_log, request)
    else:
        verified = True  # no verifier injected → assume verified (CPU stub)
        validator_used = "none"

    if not verified:
        return _penalty_result(audit_id, "verification_failed", audit_log, request, validator_used)

    # Timing via interleaved_pair
    if measure_fn is None:
        return _penalty_result(audit_id, "no_measure_fn", audit_log, request, validator_used)

    try:
        from triton_kernel_agent.measurement_policy import interleaved_pair

        parent_records, candidate_records = interleaved_pair(
            measure_fn,
            {"kernel": request.parent_kernel, "cases": request.case_suite},
            {"kernel": request.candidate_kernel, "cases": request.case_suite},
        )
        comparison = candidate_records.get("comparison", {})
        adopt = comparison.get("adopt", False)
        gain_pct = comparison.get("gain_pct", 0.0)
        speedup_ratio = 1.0 + gain_pct / 100.0 if gain_pct else 1.0
        timing_method = comparison.get("rule", "interleaved_mad_v1")
    except Exception as exc:
        return _penalty_result(audit_id, f"timing_error: {exc}", audit_log, request, validator_used)

    result = RewardResult(
        speedup_ratio=speedup_ratio,
        verified=True,
        adopt=adopt,
        timing_method=timing_method,
        validator_used=validator_used,
        audit_id=audit_id,
    )

    if audit_log is not None:
        audit_log.append({
            "audit_id": audit_id,
            "timestamp": time.time(),
            "contract_digest": request.contract_digest,
            "result": result.to_dict(),
        })

    return result


def _penalty_result(
    audit_id: str,
    error: str,
    audit_log: list[dict[str, Any]] | None,
    request: RewardRequest,
    validator_used: str = "",
) -> RewardResult:
    """Return structured penalty (never raises)."""
    result = RewardResult(
        speedup_ratio=PENALTY_SPEEDUP_RATIO,
        verified=False,
        adopt=False,
        timing_method="penalty",
        validator_used=validator_used,
        audit_id=audit_id,
        penalty=True,
        error=error,
    )
    if audit_log is not None:
        audit_log.append({
            "audit_id": audit_id,
            "timestamp": time.time(),
            "contract_digest": request.contract_digest,
            "result": result.to_dict(),
        })
    return result
