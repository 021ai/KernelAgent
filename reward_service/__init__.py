"""Reward microservice: independent timing service for RL training (M2.4 F4/F5)."""
from __future__ import annotations

from .server import (
    RewardRequest,
    RewardResult,
    handle_reward_request,
    PENALTY_SPEEDUP_RATIO,
)
from .client import RewardServiceClient

__all__ = [
    "RewardRequest",
    "RewardResult",
    "handle_reward_request",
    "RewardServiceClient",
    "PENALTY_SPEEDUP_RATIO",
]
