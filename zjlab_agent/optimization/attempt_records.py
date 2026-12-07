# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Saved optimization attempts and model-authored reflections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, TypeVar

from zjlab_agent.experience.evidence import normalize_claims
from zjlab_agent.llm_output.json_values import json_containers

from zjlab_agent.optimization.search.archive.models import format_runtime_ms


_Record = TypeVar("_Record", bound="SavedRecord")


class SavedRecord:
    @classmethod
    def from_dict(cls: type[_Record], values: Mapping[str, Any]) -> _Record:
        """Restore a record while tolerating fields from newer snapshots."""
        active = {field.name for field in fields(cls) if field.init}
        return cls(**{name: value for name, value in values.items() if name in active})


def _prompt_fields(*fields: tuple[str, Any]) -> list[str]:
    return [f"**{label}**: {value}" for label, value in fields]


def format_configuration(changes: Mapping[str, Any]) -> str:
    return ", ".join(f"{name}={value}" for name, value in changes.items())


@dataclass
class OptimizationAttempt(SavedRecord):
    """Records a single optimization attempt with its results."""

    round_num: int
    worker_id: int = 0
    bottleneck_category: str = ""
    root_cause: str = ""
    recommended_fix: str = ""
    config_changes: dict[str, str] = field(default_factory=dict)
    time_before_ms: float = 0.0
    time_after_ms: float = 0.0
    kernel_samples_ms: list[float] = field(default_factory=list)
    baseline_samples_ms: list[float] = field(default_factory=list)
    case_results: list[dict[str, Any]] = field(default_factory=list)
    case_measurements: list[dict[str, Any]] = field(default_factory=list)
    comparison: dict[str, Any] = field(default_factory=dict)
    evidence_baseline_ms: float | None = None
    improvement_pct: float = 0.0
    is_improvement: bool = False
    compute_sol_pct: float = 0.0
    memory_sol_pct: float = 0.0
    combined_sol_pct: float = 0.0
    passed_verification: bool = False
    error_message: str = ""

    def format_for_prompt(self) -> str:
        """Format attempt for inclusion in optimization prompt."""
        if not self.passed_verification:
            status = "✗ FAILED VERIFICATION"
        else:
            status = "✓ IMPROVED" if self.is_improvement else "✗ NO IMPROVEMENT"
        direction = "faster" if self.improvement_pct > 0 else "slower"
        perf_change = f"{abs(self.improvement_pct):.1f}% {direction}"

        lines = [
            f"#### Attempt {self.round_num} (Worker {self.worker_id}) [{status} {perf_change}]",
            f"**Prescription Applied**: `{self.bottleneck_category}` tier",
        ]

        if self.config_changes:
            lines.append(f"**Config**: {format_configuration(self.config_changes)}")

        lines.extend(_prompt_fields(
            ("Root Cause", self.root_cause), ("Fix Applied", self.recommended_fix),
        ))

        if self.passed_verification:
            prior = format_runtime_ms(self.time_before_ms)
            measured = format_runtime_ms(self.time_after_ms)
            lines.append(f"**Performance**: {prior} → {measured} ({perf_change})")
            lines.append(
                f"**NCU SOL (% of Peak)**: Combined: {self.combined_sol_pct:.1f}%, "
                f"Compute: {self.compute_sol_pct:.1f}%, Memory: {self.memory_sol_pct:.1f}%"
            )
        else:
            lines.append(
                f"**Error**: {self.error_message[:200] if self.error_message else 'Unknown'}"
            )

        return "\n".join(lines)



@dataclass
class Reflexion(SavedRecord):
    """Self-reflection on an optimization attempt."""

    round_num: int
    root_cause_diagnosed: str = ""
    fix_applied: str = ""
    expected_outcome: str = ""
    actual_outcome: str = ""
    performance_delta_pct: float = 0.0
    was_diagnosis_correct: bool = False
    was_fix_effective: bool = False
    reasoning: str = ""
    lessons: list[str] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    avoid_patterns: list[str] = field(default_factory=list)
    try_patterns: list[str] = field(default_factory=list)
    generation_status: str = "completed"
    generation_error: str = ""

    @classmethod
    def for_attempt(cls, attempt: OptimizationAttempt, **details: Any) -> Reflexion:
        return cls(
            round_num=attempt.round_num,
            root_cause_diagnosed=attempt.root_cause,
            fix_applied=attempt.recommended_fix,
            **details,
        )

    def format_for_prompt(self) -> str:
        """Format reflexion for inclusion in optimization prompt."""
        if self.generation_status == "failed":
            return ""
        status = "Effective" if self.was_fix_effective else "Ineffective"

        outcome = f"{self.actual_outcome} ({self.performance_delta_pct:+.1f}%)"
        lines = [f"#### Round {self.round_num} Reflection [{status}]"]
        lines.extend(_prompt_fields(
            ("Diagnosis", self.root_cause_diagnosed),
            ("Fix Applied", self.fix_applied),
            ("Expected", self.expected_outcome),
            ("Actual", outcome),
            ("Analysis", self.reasoning),
        ))
        if self.lessons:
            lines.append("**Lessons**:")
            lines.extend(f"  - {lesson}" for lesson in self.lessons)

        return "\n".join(lines)


def reflexion_for_verification_failure(attempt: OptimizationAttempt) -> Reflexion:
    """Record failed verification without requesting a model reflection."""
    return Reflexion.for_attempt(
        attempt,
        expected_outcome="Improve performance",
        actual_outcome="Failed verification",
        performance_delta_pct=0.0,
        was_diagnosis_correct=False,
        was_fix_effective=False,
        reasoning=f"Attempt failed verification: {attempt.error_message[:200] if attempt.error_message else 'Unknown error'}",
        lessons=[],
        avoid_patterns=[
            f"Similar approach to round {attempt.round_num} that failed verification"
        ],
        try_patterns=[],
        generation_status="not_requested",
    )


def fallback_reflexion(
    attempt: OptimizationAttempt, reasoning: str | None = None,
    *, error: str = "invalid_or_missing_response",
) -> Reflexion:
    """Record a failed reflection request with the original attempt metadata."""
    return Reflexion.for_attempt(
        attempt,
        expected_outcome="Improve performance by addressing bottleneck",
        actual_outcome="Improved" if attempt.is_improvement else "No improvement",
        performance_delta_pct=attempt.improvement_pct,
        reasoning=reasoning or f"Performance changed by {attempt.improvement_pct:+.1f}%",
        generation_status="failed",
        generation_error=error,
    )


def reflection_from_output(text: str, attempt: OptimizationAttempt) -> Reflexion | None:
    """Select a complete reflection even when the reply includes surrounding JSON."""
    objects = []
    for item in json_containers(text):
        if isinstance(item, dict):
            objects.append(item)
        elif len(item) == 1 and isinstance(item[0], dict):
            objects.append(item[0])
    if not objects:
        return None

    response_fields = {
        "expected_outcome", "actual_outcome", "reasoning", "lessons", "claims",
        "was_diagnosis_correct", "was_fix_effective", "avoid_patterns", "try_patterns",
    }
    if len(objects) == 1:
        reply = objects[0]
    else:
        reply = next((item for item in objects if response_fields.intersection(item)), None)
        if reply is None:
            return None

    defaults = attempt.is_improvement
    return Reflexion.for_attempt(
        attempt,
        performance_delta_pct=attempt.improvement_pct,
        expected_outcome=reply.get("expected_outcome", "Improve performance"),
        actual_outcome=reply.get("actual_outcome", ""),
        was_diagnosis_correct=reply.get("was_diagnosis_correct", defaults),
        was_fix_effective=reply.get("was_fix_effective", defaults),
        reasoning=reply.get("reasoning", ""),
        lessons=reply.get("lessons", []),
        claims=normalize_claims(reply.get("claims")),
        avoid_patterns=reply.get("avoid_patterns", []),
        try_patterns=reply.get("try_patterns", []),
    )
