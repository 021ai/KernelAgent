"""Reward service client (M2.4 F5).

HTTP/JSON client for the reward microservice. No framework dependencies.
"""
from __future__ import annotations

import json
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Any

from .server import RewardRequest, RewardResult, PENALTY_SPEEDUP_RATIO, SCHEMA_VERSION


@dataclass
class RewardServiceClient:
    """Client for the reward microservice."""

    server_url: str = "http://localhost:8765"
    timeout_s: float = 30.0

    def compute_reward(
        self,
        request: RewardRequest,
        *,
        timeout_s: float | None = None,
    ) -> RewardResult:
        """Send reward request to server, return structured result.

        On timeout/network error: returns penalty result (never raises).
        """
        timeout = timeout_s if timeout_s is not None else self.timeout_s
        payload = json.dumps({
            "candidate_kernel": request.candidate_kernel,
            "parent_kernel": request.parent_kernel,
            "case_suite": request.case_suite,
            "contract_digest": request.contract_digest,
            "direction": request.direction,
        }).encode()

        url = f"{self.server_url}/reward"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode())
        except urllib.error.URLError as exc:
            return RewardResult(
                speedup_ratio=PENALTY_SPEEDUP_RATIO,
                verified=False,
                adopt=False,
                timing_method="client_error",
                validator_used="",
                audit_id="",
                penalty=True,
                error=f"connection: {exc}",
            )
        except TimeoutError:
            return RewardResult(
                speedup_ratio=PENALTY_SPEEDUP_RATIO,
                verified=False,
                adopt=False,
                timing_method="client_timeout",
                validator_used="",
                audit_id="",
                penalty=True,
                error=f"timeout after {timeout}s",
            )

        return RewardResult(
            speedup_ratio=body.get("speedup_ratio", PENALTY_SPEEDUP_RATIO),
            verified=body.get("verified", False),
            adopt=body.get("adopt", False),
            timing_method=body.get("timing_method", ""),
            validator_used=body.get("validator_used", ""),
            audit_id=body.get("audit_id", ""),
            penalty=body.get("penalty", False),
            error=body.get("error", ""),
        )
