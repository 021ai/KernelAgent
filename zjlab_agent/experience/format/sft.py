"""SFT sample rendering with dual-filter strictness (M2.4 F1/F2).

Translation class (loose): verified=True suffices, speedup not counted.
Improvement class (strict): speedup>1 required under strict=True.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "format_sft_v1"

FILTER_TRANSLATION_LOOSE = "translation_loose"
FILTER_IMPROVEMENT_STRICT = "improvement_strict"


@dataclass(frozen=True)
class SFTSample:
    """One SFT JSONL row (LLaMA-Factory compatible)."""

    instruction: str
    input: str
    output: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "instruction": self.instruction,
                "input": self.input,
                "output": self.output,
                "meta": self.meta,
            },
            ensure_ascii=False,
        )


def _prompt_contract_only(contract: Any) -> str:
    """Render contract as instruction text (translation class)."""
    if hasattr(contract, "to_dict"):
        d = contract.to_dict()
    elif isinstance(contract, dict):
        d = contract
    else:
        d = {"raw": str(contract)}
    return json.dumps(d, ensure_ascii=False, sort_keys=True)


def _meta_from_sample(sample: Any, kind: str) -> dict[str, Any]:
    """Extract meta fields from a CertifiedSample-like object."""
    bc = getattr(sample, "birth_cell", None)
    birth = bc.to_dict() if hasattr(bc, "to_dict") else (bc if isinstance(bc, dict) else {})
    return {
        "family": birth.get("family", ""),
        "signature_digest": birth.get("operator_signature_digest", ""),
        "platform": birth.get("platform", ""),
        "birth_cell": birth,
        "kind": kind,
    }


def render_sft_translation(
    certified_sample: Any,
    contract: Any,
    pytorch_reference: str,
) -> SFTSample | None:
    """Translation class: (contract + PyTorch ref) -> initial kernel.

    Loose filter: only verified=True required; speedup not counted.
    Returns None if sample is not verified.
    """
    # Verified comes from decision_snapshot (gate-2 result), not the sample object.
    # CertifiedSample.verified is a class-level default, not per-instance state.
    snap = getattr(certified_sample, "decision_snapshot", {}) or {}
    verified = snap.get("verified", True)  # certified samples are verified by gate-2
    if not verified:
        return None
    kernel = getattr(certified_sample, "kernel_code", "")
    meta = _meta_from_sample(certified_sample, "translation")
    return SFTSample(
        instruction=_prompt_contract_only(contract),
        input=pytorch_reference,
        output=kernel,
        meta=meta,
    )


def render_sft_improvement(
    certified_sample: Any,
    contract: Any,
    parent_kernel: str,
    diagnosis_summary: str,
    best_step_kernel: str,
    *,
    strict: bool = True,
) -> SFTSample | None:
    """Improvement class: (contract + parent + diagnosis) -> best-step kernel.

    Strict filter (strict=True): speedup>1 required.
    strict=False: only verified required (control arm for dual-filter switch).
    Returns None if sample fails the filter.
    """
    snap = getattr(certified_sample, "decision_snapshot", {}) or {}
    verified = snap.get("verified", True)
    if not verified:
        return None
    if strict:
        speedup = snap.get("speedup", None)
        if speedup is None:
            # Try noise_aware_comparison
            nac = snap.get("noise_aware_comparison", {}) or {}
            speedup = nac.get("speedup", None)
        if speedup is None or speedup <= 1.0:
            return None
    instruction = _prompt_contract_only(contract)
    input_text = (
        f"# Parent kernel\n{parent_kernel}\n\n# Diagnosis\n{diagnosis_summary}"
    )
    meta = _meta_from_sample(certified_sample, "improvement")
    meta["best_step"] = True
    return SFTSample(
        instruction=instruction,
        input=input_text,
        output=best_step_kernel,
        meta=meta,
    )
