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
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Prompt rendering for the Fuse orchestrator
# - Deterministic, stateless per iteration
# - Cycle through the configured wording variants
# - System + User messages only (Responses API input schema)


VARIANT_WORDINGS: tuple[str, ...] = (
    "Rewrite the provided model into fusable subgraph modules with explicit input/output shapes.",
    "Refactor the given model into fusion-friendly submodules, specifying exact tensor shapes.",
    "Decompose the model into subgraphs suitable for fusion; document all input/output shapes.",
    "Split the model into fusable modules and clearly state the shape contracts for each.",
    "Every fused subgraph must be packaged as its own nn.Module (no inline nn.* ops at top level)",
)

BASE_DEVELOPER_PROMPT = (
    "You are an expert PyTorch engineer focused on inference-only graph fusion.\n\n"
    "Hard requirements:\n"
    "- Return ONE runnable Python file, fenced as a single ```python block.\n"
    "- Each fused subgraph must be represented by its own nn.Module class with a clearly documented forward; do not leave raw nn.* ops inline in the top-level Model.\n"
    "- Include a function run_tests() that validates numerical equivalence to the original using helpers in the problem file. "
    "On success, run_tests() must print 'PASS' and exit(0).\n"
    "- If you cannot implement run_tests(), then at minimum print the exact sentinel ALL_TESTS_PASSED and exit(0) when tests succeed.\n"
    "- No network or file I/O outside the current directory. Avoid extra dependencies.\n"
    "- Deterministic: set seeds where relevant.\n\n"
    "Fusion guidance:\n"
    "- Detect scaled dot-product attention patterns and aggressively fuse the entire block (QKV linears, splits/reshapes, scaled QK^T, causal masking, ReLU or gating, applying V, and head merge) into a single attention subgraph whenever feasible.\n"
    "- Only decompose attention into smaller subgraphs when you are certain fusion is impossible.\n\n"
    "Iteration contract:\n"
    "- On each attempt, re-emit the entire single-file solution.\n"
    "- When ERROR_CONTEXT is provided, carefully analyze and fix issues, then re-emit the whole file.\n"
)

SYSTEM_PROMPT = "Return a single runnable Python file only."


@dataclass(frozen=True)
class RenderedPrompt:
    system: str
    user: str
    extras: dict[str, Any]


_PLATFORM_GUIDANCE = {
    "musa": (
        "\nTarget platform is MUSA. Keep the fused PyTorch module and its "
        "run_tests device-neutral, prefer device='musa' and torch.musa, "
        "and do not introduce torch.cuda monkey patches."
    ),
    "xpu": (
        "\nTarget platform is Intel XPU. Prefer device='xpu' and torch.xpu "
        "in generated validation code."
    ),
}
_MODEL_VERBOSITY = (("gpt-5", "high"), ("o4-mini", "medium"))


def _prompt_prefix(variant_index: int, target_platform: str) -> tuple[str, ...]:
    wording = VARIANT_WORDINGS[variant_index % len(VARIANT_WORDINGS)]
    base = (wording, "", BASE_DEVELOPER_PROMPT)
    guidance = _PLATFORM_GUIDANCE.get(target_platform)
    return (*base, guidance) if guidance else base


def _render_user(
    prefix: tuple[str, ...], attempt_index: int, error_context: str | None, content: str,
) -> str:
    sections = [*prefix, "", f"ATTEMPT: {attempt_index}"]
    if error_context:
        sections.extend(("", "ERROR_CONTEXT:", error_context.strip()))
    return "\n".join((*sections, "", "PROBLEM_FILE_CONTENT:", content))


def build_user_prompt(
    attempt_index: int,
    problem_file_content: str,
    error_context: str | None,
    variant_index: int,
    target_platform: str = "cuda",
) -> str:
    return _render_user(
        _prompt_prefix(variant_index, target_platform),
        attempt_index, error_context, problem_file_content,
    )


@dataclass(frozen=True)
class FusionPrompt:
    problem_path: Path
    prefix: tuple[str, ...]
    reasoning: bool
    verbosity: str | None
    seed: int | None

    @classmethod
    def prepare(
        cls,
        problem_path: Path,
        variant_index: int,
        enable_reasoning_extras: bool,
        *,
        seed: int | None = None,
        model_name: str | None = None,
        target_platform: str = "cuda",
    ) -> FusionPrompt:
        verbosity = None
        if enable_reasoning_extras and model_name:
            verbosity = next(
                (level for family, level in _MODEL_VERBOSITY if model_name.startswith(family)),
                None,
            )
        return cls(problem_path, _prompt_prefix(variant_index, target_platform),
                   enable_reasoning_extras, verbosity, seed)

    def render(self, attempt_index: int, error_context: str | None) -> RenderedPrompt:
        content = self.problem_path.read_text(encoding="utf-8")
        user = _render_user(self.prefix, attempt_index, error_context, content)
        extras: dict[str, Any] = {} if self.seed is None else {"seed": self.seed}
        if self.reasoning:
            text: dict[str, Any] = {"format": {"type": "text"}}
            if self.verbosity is not None:
                text["verbosity"] = self.verbosity
            extras.update(reasoning={"effort": "high"}, text=text)
        return RenderedPrompt(system=SYSTEM_PROMPT, user=user, extras=extras)


def render_prompt(
    problem_path: Path,
    variant_index: int,
    attempt_index: int,
    error_context: str | None,
    enable_reasoning_extras: bool,
    seed: int | None = None,
    model_name: str | None = None,
    target_platform: str = "cuda",
) -> RenderedPrompt:
    """Render a single fusion request."""
    prompt = FusionPrompt.prepare(
        problem_path, variant_index, enable_reasoning_extras,
        seed=seed, model_name=model_name, target_platform=target_platform,
    )
    return prompt.render(attempt_index, error_context)
