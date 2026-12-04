"""T15 — MUSA optimization prompt templates (2-A / 2-B / 2-C / 2-D).

Covers the four changes that made the MUSA *optimization* prompt carry real
information instead of a 667-character stub:

* **2-A** ``templates/musa_kernel_optimization.j2`` — target hardware block
  (with ``sm_count`` / ``memory_gb`` aliases and raw-property fallbacks),
  roofline block, diagnosis block, prior-experience / attempts / reflexions /
  error-feedback blocks, performance target and the MUSA hard constraints.
* **2-B** ``templates/musa_kernel_optimization_matmul.j2`` — 7-item matmul
  knob checklist, included on top of the base template.
* **2-C** ``templates/musa_kernel_optimization_reduction.j2`` — 8-item
  reduction knob checklist, included on top of the base template.
* **2-D** ``knowledge/musa/{matmul,reduction}.md`` — the parameter-space
  sections retrieved by :class:`MUSAKnowledgePack`.

Everything here is CPU-only: the templates are rendered through the real
:class:`PromptManager` and the knowledge pack reads real files from disk.
"""

from __future__ import annotations

import pytest

from triton_kernel_agent.musa_knowledge import MUSAKnowledgePack
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationAttempt,
    Reflexion,
)
from triton_kernel_agent.platform_config import get_platform
from triton_kernel_agent.prompt_manager import PromptManager

# ---------------------------------------------------------------------------
# Problem fixtures — the operator family is inferred from the source text by
# ``ProblemContextBuilder`` -> ``build_operator_signature``, so these must stay
# recognisable (``torch.matmul`` -> matmul, the word "reduction" -> reduction).
# ---------------------------------------------------------------------------

MATMUL_PROBLEM = """
import torch
M, N, K = 512, 512, 512
class Model:
    def forward(self, a, b):
        return torch.matmul(a, b)
def get_inputs():
    return [
        torch.randn((M, K), dtype=torch.float32),
        torch.randn((K, N), dtype=torch.float32),
    ]
def get_init_inputs():
    return []
"""

REDUCTION_PROBLEM = """
import torch
M, N = 1024, 2048
class Model:
    def forward(self, x):
        # row-wise reduction over the last dim
        return torch.sum(x, dim=-1)
def get_inputs():
    return [torch.randn((M, N), dtype=torch.float32)]
def get_init_inputs():
    return []
"""

# ``attention`` has no dedicated MUSA optimization template, so it must fall
# back to the base template only.
ATTENTION_PROBLEM = """
import torch
B, H, S, D = 2, 8, 128, 64
class Model:
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)
def get_inputs():
    return [
        torch.randn((B, H, S, D)),
        torch.randn((B, H, S, D)),
        torch.randn((B, H, S, D)),
    ]
def get_init_inputs():
    return []
"""

MUSA_SPECS = {
    "name": "MTT S5000",
    "sm_count": 60,
    "memory_gb": 79.9,
    "platform": "musa",
}

ROOFLINE = {
    "bottleneck": "underutilized",
    "compute_sol_pct": 7.0,
    "memory_sol_pct": 3.5,
    "efficiency_pct": 7.0,
    "headroom_pct": 93.0,
    "at_roofline": False,
    "uses_tensor_cores": False,
    "warnings": [],
}


@pytest.fixture(scope="module")
def manager() -> PromptManager:
    return PromptManager(target_platform=get_platform("musa"), kernel_backend="musa")


def _render(manager: PromptManager, problem: str = MATMUL_PROBLEM, **overrides) -> str:
    """Render the MUSA optimization prompt with a fully-populated baseline."""
    kwargs = dict(
        problem_description=problem,
        kernel_code="// kernel.mu stub",
        gpu_specs=dict(MUSA_SPECS),
        roofline=dict(ROOFLINE),
        category="underutilized",
        summary="low MP throughput",
        reasoning="compute and memory SOL are both below 10%",
        root_cause={
            "cause": "barrier inside the stride loop",
            "evidence": [{"metric": "mcu::mem_busy", "value": 2.8}],
        },
        recommended_fix={
            "fix": "use __shfl_down_sync for the first 5 levels",
            "rationale": "1 barrier instead of 8",
        },
    )
    kwargs.update(overrides)
    return manager.render_kernel_optimization_prompt(**kwargs)


# ---------------------------------------------------------------------------
# Group 1 — base template structure (2-A)
# ---------------------------------------------------------------------------


def test_base_template_renders_target_hardware_from_aliases(manager):
    prompt = _render(manager)
    assert "## Target hardware" in prompt
    assert "- Device: MTT S5000" in prompt
    # ``sm_count`` alias wins over ``multi_processor_count``.
    assert "- Multi-processor count: 60" in prompt
    # ``memory_gb`` alias wins over ``total_memory / 1 GiB``.
    assert "- Total memory: 79.9 GB" in prompt
    assert "- Toolchain: mcc (clang-based) with MUSAExtension + BuildExtension" in prompt
    assert "Shared-memory budget" in prompt


def test_base_template_renders_roofline_block(manager):
    prompt = _render(manager)
    assert "## Roofline (measured)" in prompt
    # ``bottleneck`` is upper-cased by the template filter.
    assert "- Primary bottleneck: UNDERUTILIZED" in prompt
    assert "- Compute SOL: 7.0%" in prompt
    assert "- Memory SOL: 3.5%" in prompt
    assert "- Efficiency: 7.0% (headroom 93.0%)" in prompt
    assert "- At roofline: No" in prompt
    assert "- Tensor cores: Inactive" in prompt


def test_base_template_renders_diagnosis_block(manager):
    prompt = _render(manager)
    assert "## Diagnosis" in prompt
    assert "Category: underutilized" in prompt
    assert "Summary: low MP throughput" in prompt
    assert "Reasoning: compute and memory SOL are both below 10%" in prompt
    assert "**Root cause:** barrier inside the stride loop" in prompt
    assert "Evidence: mcu::mem_busy=2.8" in prompt
    assert "**Recommended fix:** use __shfl_down_sync for the first 5 levels" in prompt
    assert "Rationale: 1 barrier instead of 8" in prompt


def test_base_template_renders_musa_hard_constraints(manager):
    prompt = _render(manager)
    assert "## Hard constraints (MUSA)" in prompt
    for constraint in (
        "Keep real computation in `kernel.mu`",
        "Never write `<<<grid, block>>>` in `binding.cpp`",
        "Never fetch or pass a MUSA stream",
        "Keep every cross-file signature literally identical",
        "Declare dynamic shared memory with ONE concrete type",
        "Do not replace native computation with PyTorch eager operators",
    ):
        assert constraint in prompt, constraint


def test_base_template_renders_output_format_contract(manager):
    prompt = _render(manager)
    assert "## Output format" in prompt
    for filename in ("kernel.py", "binding.cpp", "kernel.mu", "setup.py"):
        assert f"FILE: {filename}" in prompt, filename
    # The four FILE blocks must appear in this exact order.
    order = [prompt.index(f"FILE: {name}") for name in
             ("kernel.py", "binding.cpp", "kernel.mu", "setup.py")]
    assert order == sorted(order)


# ---------------------------------------------------------------------------
# Group 2 — hardware fallback branches (2-A)
# ---------------------------------------------------------------------------


def test_hardware_block_falls_back_to_raw_device_properties(manager):
    """Without the 1-F aliases the template must use the raw torch_musa keys."""
    prompt = _render(
        manager,
        gpu_specs={
            "name": "MTT S5000",
            "multi_processor_count": 60,
            "total_memory": 85813358592,
            "platform": "musa",
        },
    )
    assert "- Multi-processor count: 60" in prompt
    # 85813358592 / 1073741824 == 79.92... -> "%.1f" -> 79.9
    assert "- Total memory: 79.9 GB" in prompt


def test_hardware_block_degrades_gracefully_without_specs(manager):
    """An empty ``gpu_specs`` must not drop the whole hardware section."""
    prompt = _render(manager, gpu_specs={})
    assert "## Target hardware" in prompt
    assert "- Toolchain: mcc (clang-based)" in prompt
    assert "- Device:" not in prompt
    assert "- Multi-processor count:" not in prompt
    assert "- Total memory:" not in prompt


# ---------------------------------------------------------------------------
# Group 3 — optional sections are absent when not supplied (2-A)
# ---------------------------------------------------------------------------


def test_optional_sections_absent_by_default(manager):
    prompt = _render(manager, roofline={})
    assert "## Roofline (measured)" not in prompt
    assert "## Relevant prior experience" not in prompt
    assert "## Recent attempts" not in prompt
    assert "## Self-reflection" not in prompt
    assert "## Previous attempt failed" not in prompt
    # The mandatory sections must still be there.
    assert "## Diagnosis" in prompt
    assert "## Hard constraints (MUSA)" in prompt


def test_roofline_warnings_line_only_when_present(manager):
    without = _render(manager)
    assert "- Warnings:" not in without

    with_warnings = _render(
        manager,
        roofline={**ROOFLINE, "warnings": ["low occupancy", "no tensor cores"]},
    )
    assert "- Warnings: low occupancy; no tensor cores" in with_warnings


# ---------------------------------------------------------------------------
# Group 4 — optional sections render their payload when supplied (2-A)
# ---------------------------------------------------------------------------


def test_recent_attempts_section_renders_failed_attempt(manager):
    attempt = OptimizationAttempt(
        round_num=1,
        worker_id=0,
        bottleneck_category="memory",
        root_cause="scalar global loads",
        recommended_fix="switch to float4 loads",
        passed_verification=False,
        error_message="mcc: error: identifier float4 is undefined",
    )
    prompt = _render(manager, recent_attempts=[attempt])
    assert "## Recent attempts (do NOT repeat a direction that already failed)" in prompt
    assert "#### Attempt 1 (Worker 0)" in prompt
    assert "✗ FAILED VERIFICATION" in prompt
    assert "**Root Cause**: scalar global loads" in prompt
    assert "**Fix Applied**: switch to float4 loads" in prompt
    assert "mcc: error: identifier float4 is undefined" in prompt


def test_recent_attempts_section_renders_improved_attempt(manager):
    attempt = OptimizationAttempt(
        round_num=2,
        worker_id=1,
        bottleneck_category="compute",
        root_cause="register spills",
        recommended_fix="reduce TM*TN",
        time_before_ms=1.0,
        time_after_ms=0.9,
        improvement_pct=10.0,
        is_improvement=True,
        passed_verification=True,
        combined_sol_pct=12.0,
        compute_sol_pct=7.0,
        memory_sol_pct=5.0,
    )
    prompt = _render(manager, recent_attempts=[attempt])
    assert "#### Attempt 2 (Worker 1)" in prompt
    assert "✓ IMPROVED" in prompt
    assert "**Performance**: 1.0000ms → 0.9000ms" in prompt
    assert "Combined: 12.0%, Compute: 7.0%, Memory: 5.0%" in prompt


def test_reflexion_section_renders_avoid_and_prioritize(manager):
    reflexion = Reflexion(
        round_num=1,
        root_cause_diagnosed="scalar loads saturate the LSU",
        fix_applied="float4 loads",
        expected_outcome="2x fewer transactions",
        actual_outcome="1.1x",
        performance_delta_pct=10.0,
        was_fix_effective=True,
        reasoning="the load loop was not the bottleneck",
        lessons=["measure before vectorising"],
        avoid_patterns=["scalar loads"],
        try_patterns=["float4"],
    )
    prompt = _render(manager, reflexions=[reflexion])
    assert "## Self-reflection" in prompt
    assert "#### Round 1 Reflection [Effective]" in prompt
    assert "**Diagnosis**: scalar loads saturate the LSU" in prompt
    assert "**Actual**: 1.1x (+10.0%)" in prompt
    assert "  - measure before vectorising" in prompt
    assert "Guidance for this round:" in prompt
    assert "- AVOID: scalar loads" in prompt
    assert "- PRIORITIZE: float4" in prompt


def test_failed_reflexion_renders_nothing(manager):
    """``generation_status == "failed"`` must not leak a half-built block."""
    reflexion = Reflexion(round_num=3, generation_status="failed")
    prompt = _render(manager, reflexions=[reflexion])
    assert "## Self-reflection" in prompt  # the list is non-empty
    assert "#### Round 3 Reflection" not in prompt


def test_error_feedback_and_rag_context_sections(manager):
    prompt = _render(
        manager,
        error_feedback="mcc: error: too many resources requested for launch",
        rag_context="prior pattern: pad the shared stride by +1",
    )
    assert "## Previous attempt failed" in prompt
    assert "mcc: error: too many resources requested for launch" in prompt
    assert "## Relevant prior experience" in prompt
    assert "prior pattern: pad the shared stride by +1" in prompt


# ---------------------------------------------------------------------------
# Group 5 — performance target branches (2-A)
# ---------------------------------------------------------------------------


def test_performance_target_with_baseline_and_current_best(manager):
    prompt = _render(manager, pytorch_baseline_ms=1.2345, current_best_ms=1.0)
    assert "- PyTorch eager baseline: 1.2345 ms" in prompt
    assert "- Current best kernel: 1.0000 ms" in prompt
    assert "- Target: at least 10% faster (< 0.9000 ms)" in prompt


def test_performance_target_with_baseline_only(manager):
    prompt = _render(manager, pytorch_baseline_ms=1.0)
    assert "- PyTorch eager baseline: 1.0000 ms" in prompt
    assert "- Current best kernel:" not in prompt
    assert "- Target: at least 10% faster than eager (< 0.9000 ms)" in prompt


def test_performance_target_without_any_timing(manager):
    prompt = _render(manager)
    assert "- PyTorch eager baseline:" not in prompt
    assert "- Current best kernel:" not in prompt
    assert "- Target:" not in prompt
    assert "- Preserve the numerical contract" in prompt


# ---------------------------------------------------------------------------
# Group 6 — matmul family template (2-B)
# ---------------------------------------------------------------------------


def test_matmul_family_template_is_selected_and_complete(manager):
    prompt = _render(manager, problem=MATMUL_PROBLEM)
    assert prompt.startswith("## Matmul optimization focus (MUSA)")
    for item in (
        "**Tile geometry**",
        "**Thread block shape**",
        "**Register tiling**",
        "**Shared-memory double buffering**",
        "**Vectorized global loads**",
        "**Bank-conflict padding**",
        "**Epilogue**",
    ):
        assert item in prompt, item
    # Concrete knob values the LLM is told to explore.
    assert "`BM in {64, 128}`" in prompt
    assert "`BK in {16, 32, 64}`" in prompt
    assert "`tx*ty == THREADS`" in prompt
    assert "`TM*TN <= 64`" in prompt
    assert "`As[BM][BK+1]`" in prompt
    assert "`float4`" in prompt
    assert "Report the concrete before -> after values for every knob you touch." in prompt


def test_matmul_family_template_includes_base_template(manager):
    prompt = _render(manager, problem=MATMUL_PROBLEM)
    assert "Optimize this native MUSA kernel bundle" in prompt
    assert "## Target hardware" in prompt
    assert "## Hard constraints (MUSA)" in prompt
    assert "## Output format" in prompt


# ---------------------------------------------------------------------------
# Group 7 — reduction family template (2-C)
# ---------------------------------------------------------------------------


def test_reduction_family_template_is_selected_and_complete(manager):
    prompt = _render(manager, problem=REDUCTION_PROBLEM)
    assert prompt.startswith("## Reduction optimization focus (MUSA)")
    for item in (
        "**Reduction hierarchy**",
        "**Block size**",
        "**Elements per thread**",
        "**Vector width**",
        "**Shared-memory footprint**",
        "**Barrier count**",
        "**Accumulation precision**",
        "**Numerical stability**",
    ):
        assert item in prompt, item
    assert "`__shfl_down_sync`" in prompt
    assert "`{128, 256, 512, 1024}`" in prompt
    assert "1 barrier instead of 8" in prompt
    assert "Report the concrete before -> after values for every knob you touch." in prompt


def test_reduction_family_template_includes_base_template(manager):
    prompt = _render(manager, problem=REDUCTION_PROBLEM)
    assert "Optimize this native MUSA kernel bundle" in prompt
    assert "## Hard constraints (MUSA)" in prompt


# ---------------------------------------------------------------------------
# Group 8 — families without a dedicated template fall back to the base one
# ---------------------------------------------------------------------------


def test_unknown_family_falls_back_to_base_template_only(manager):
    prompt = _render(manager, problem=ATTENTION_PROBLEM)
    assert "## Matmul optimization focus" not in prompt
    assert "## Reduction optimization focus" not in prompt
    assert "Optimize this native MUSA kernel bundle" in prompt
    assert "## Hard constraints (MUSA)" in prompt


# ---------------------------------------------------------------------------
# Group 9 — knowledge pack parameter space (2-D)
# ---------------------------------------------------------------------------


def test_matmul_knowledge_exposes_parameter_space():
    text = MUSAKnowledgePack().retrieve("matmul")
    assert "### Matmul guidance" in text
    assert "### MUSA matmul parameter space" in text
    assert "`BM in {64,128}`" in text
    assert "`TM*TN <= 64`" in text
    assert "`As[BM][BK+1]`" in text
    assert "`float4`" in text


def test_reduction_knowledge_exposes_parameter_space():
    text = MUSAKnowledgePack().retrieve("reduction")
    assert "### Reduction guidance" in text
    assert "### MUSA reduction parameter space" in text
    assert "`threads in {128,256,512,1024}`" in text
    assert "1 barrier instead of 8" in text
    assert "`float4`" in text


@pytest.mark.parametrize(
    "operator_type, expected_section, forbidden_section",
    [
        ("gemm", "### MUSA matmul parameter space", "### MUSA reduction parameter space"),
        ("matmul", "### MUSA matmul parameter space", "### MUSA reduction parameter space"),
        ("softmax", "### MUSA reduction parameter space", "### MUSA matmul parameter space"),
        ("reduction", "### MUSA reduction parameter space", "### MUSA matmul parameter space"),
    ],
)
def test_knowledge_aliases_resolve_to_the_right_family(
    operator_type, expected_section, forbidden_section
):
    text = MUSAKnowledgePack().retrieve(operator_type)
    assert expected_section in text
    assert forbidden_section not in text


def test_knowledge_pack_returns_empty_for_unknown_operator():
    """``unknown`` maps to ``common`` only; with no common.md there is nothing."""
    text = MUSAKnowledgePack().retrieve("unknown")
    assert "### MUSA matmul parameter space" not in text
    assert "### MUSA reduction parameter space" not in text


# ---------------------------------------------------------------------------
# Group 10 — the knowledge pack is actually injected into the prompt (2-D)
# ---------------------------------------------------------------------------


def test_matmul_prompt_contains_matmul_knowledge(manager):
    prompt = _render(manager, problem=MATMUL_PROBLEM)
    assert "## MUSA knowledge relevant to this operator" in prompt
    assert "### MUSA matmul parameter space" in prompt
    assert "### MUSA reduction parameter space" not in prompt


def test_reduction_prompt_contains_reduction_knowledge(manager):
    prompt = _render(manager, problem=REDUCTION_PROBLEM)
    assert "## MUSA knowledge relevant to this operator" in prompt
    assert "### MUSA reduction parameter space" in prompt
    assert "### MUSA matmul parameter space" not in prompt


# ---------------------------------------------------------------------------
# Group 11 — size regression guard
# ---------------------------------------------------------------------------


def test_matmul_optimization_prompt_is_substantially_enriched(manager):
    """Before 2-A~2-D the MUSA optimization prompt was ~667 characters.

    The enriched prompt must stay well above that so a future template edit
    cannot silently strip the hardware / roofline / knowledge sections.
    """
    prompt = _render(manager, problem=MATMUL_PROBLEM)
    assert len(prompt) > 5000, f"prompt shrank to {len(prompt)} chars"


def test_reduction_optimization_prompt_is_substantially_enriched(manager):
    prompt = _render(manager, problem=REDUCTION_PROBLEM)
    assert len(prompt) > 5000, f"prompt shrank to {len(prompt)} chars"