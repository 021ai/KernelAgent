"""RL prompt rendering (M2.4 F3).

Each prompt carries contract + parent kernel; reward_spec references the
reward microservice endpoint (runtime evaluation, not cached results).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "format_rl_v1"

DEFAULT_GROUP_SIZE = 8
DEFAULT_REWARD_ENDPOINT = "http://localhost:8765/reward"
DEFAULT_REWARD_METRIC = "speedup_ratio_vs_parent"

# D1: where the baseline kernel in ``prompt.parent_kernel`` came from.
# ``parent_ref`` is a real lineage edge recorded in the ledger;
# ``seed_fallback`` is the session's seed kernel used because the edge was
# lost upstream.  The distinction is kept in the row so a fallback baseline
# can be down-weighted instead of being trusted as a true parent.
PARENT_SOURCE_PARENT_REF = "parent_ref"
PARENT_SOURCE_SEED_FALLBACK = "seed_fallback"
PARENT_SOURCES = (PARENT_SOURCE_PARENT_REF, PARENT_SOURCE_SEED_FALLBACK)


@dataclass(frozen=True)
class RLRecord:
    """One RL JSONL row for GRPO-style training."""

    prompt: dict[str, Any]
    gen_params: dict[str, Any]
    reward_spec: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "prompt": self.prompt,
                "gen_params": self.gen_params,
                "reward_spec": self.reward_spec,
                "meta": self.meta,
            },
            ensure_ascii=False,
        )


def render_rl_prompt(
    certified_sample: Any,
    contract: Any,
    parent_kernel: str,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    reward_endpoint: str = DEFAULT_REWARD_ENDPOINT,
    reward_metric: str = DEFAULT_REWARD_METRIC,
    parent_source: str = PARENT_SOURCE_PARENT_REF,
) -> RLRecord:
    """Render one RL record: contract + parent kernel, reward via microservice.

    reward_spec does NOT carry evaluation results — results are computed at
    runtime by the reward microservice (R8 mitigation: no stale semantics).

    ``parent_source`` records how the baseline was obtained (D1).  A
    ``seed_fallback`` baseline is a real kernel but not the program this
    candidate actually improved on, so ``reward_spec.baseline`` is set to
    ``"seed"`` and the row can be down-weighted downstream.
    """
    if hasattr(contract, "to_dict"):
        contract_d = contract.to_dict()
    elif isinstance(contract, dict):
        contract_d = contract
    else:
        contract_d = {"raw": str(contract)}

    bc = getattr(certified_sample, "birth_cell", None)
    birth = bc.to_dict() if hasattr(bc, "to_dict") else (bc if isinstance(bc, dict) else {})

    contract_digest = birth.get("operator_signature_digest", "")

    return RLRecord(
        prompt={
            "contract": contract_d,
            "parent_kernel": parent_kernel,
        },
        gen_params={
            "n": group_size,
            "reasoning": "low",
        },
        reward_spec={
            "endpoint": reward_endpoint,
            "metric": reward_metric,
            "award_fn": "pct",
            "contract_digest": contract_digest,
            "baseline": (
                "parent" if parent_source == PARENT_SOURCE_PARENT_REF else "seed"
            ),
        },
        meta={
            "family": birth.get("family", ""),
            "signature_digest": contract_digest,
            "platform": birth.get("platform", ""),
            "birth_cell": birth,
            "kind": "rl",
            "parent_source": parent_source,
        },
    )
