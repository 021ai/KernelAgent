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

"""Prompt Manager for handling Jinja2 templates."""

from dataclasses import dataclass
from pathlib import Path

from . import _RESOURCE_ROOT

from zjlab_agent.targets.devices import PlatformConfig, default_platform_config
from zjlab_agent.targets.backends import (
    KernelBackendConfig,
    get_kernel_backend,
    require_kernel_platform,
)
from .knowledge import MUSAKnowledgePack
from zjlab_agent.diagnostics.signals.bottleneck_results import BottleneckFocus
from zjlab_agent.optimization.attempt_records import format_configuration
from .context import ProblemContextBuilder
from .catalog import PromptTemplateCatalog

try:
    from jinja2 import Environment, FileSystemLoader, Template

    JINJA2_AVAILABLE = True
except ImportError:
    JINJA2_AVAILABLE = False
    Environment = None
    FileSystemLoader = None
    Template = None


@dataclass(frozen=True)
class OptimizationPromptInputs:
    kernel_code: str
    gpu_specs: dict
    roofline: dict
    bottleneck: BottleneckFocus
    pytorch_baseline_ms: float | None
    current_best_ms: float | None
    error_feedback: str | None
    recent_attempts: list | None
    reflexions: list | None
    rag_context: str | None

    def template_fields(self) -> dict:
        return {**vars(self), "bottleneck": self.bottleneck.prompt_fields()}


class PromptManager:
    """
    Manages Jinja2 templates for prompt generation.

    This class provides a centralized way to load and render templates
    for test generation, kernel generation, and kernel refinement.
    """

    # Templates that can be overridden via config
    _OVERRIDABLE = {"kernel_optimization", "reflexion_prompt", "triton_guidelines"}

    def __init__(
        self,
        templates_dir: str | None = None,
        target_platform: PlatformConfig | None = None,
        kernel_backend: KernelBackendConfig | str = "triton",
        template_overrides: dict[str, str] | None = None,
    ):
        """
        Initialize the prompt manager.

        Args:
            templates_dir: Path to the templates directory. If None, uses default.
            target_platform: Target platform PlatformConfig
            template_overrides: Optional dict mapping logical template names to
                absolute file paths for custom .j2 files.  Only the optimization
                templates (kernel_optimization, reflexion_prompt, triton_guidelines)
                can be overridden; other keys are ignored.
        """
        if not JINJA2_AVAILABLE:
            raise ImportError(
                "Jinja2 is not available. Please install it with: pip install jinja2"
            )

        if target_platform is None:
            target_platform = default_platform_config()
        self.target_platform = target_platform
        self.kernel_backend = (
            get_kernel_backend(kernel_backend)
            if isinstance(kernel_backend, str)
            else kernel_backend
        )
        self.problem_context_builder = ProblemContextBuilder()
        self.musa_knowledge = MUSAKnowledgePack()
        require_kernel_platform(self.kernel_backend, target_platform.name)
        # Set up templates directory
        if templates_dir:
            self.templates_dir = Path(templates_dir)
        else:
            # Default to bundled templates directory within the package
            self.templates_dir = _RESOURCE_ROOT / "templates"

        if not self.templates_dir.exists():
            raise FileNotFoundError(
                f"Templates directory not found: {self.templates_dir}"
            )

        # Initialize Jinja2 environment
        self.env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            trim_blocks=True,
            lstrip_blocks=True,
        )

        self._catalog = PromptTemplateCatalog(
            self.env, self.templates_dir, self.kernel_backend,
            template_overrides if template_overrides is not None else {}, self._OVERRIDABLE,
        )

    @property
    def templates(self) -> dict[str, Template]:
        return self._catalog.entries

    @templates.setter
    def templates(self, entries: dict[str, Template]) -> None:
        self._catalog.entries = entries

    def _render_kernel_prompt(self, stage: str, problem_description: str, **values) -> str:
        context = self.problem_context_builder.build(problem_description)
        knowledge = (
            self.musa_knowledge.retrieve(context.operator_type)
            if self.kernel_backend.name == "musa"
            else ""
        )
        template = self._catalog.kernel(stage, context.operator_type)

        if stage in ("generation", "refinement"):
            if values["triton_guidelines"] is None:
                values["triton_guidelines"] = self.render_triton_guidelines()
            values["kernel_guidance"] = self.target_platform.kernel_guidance

        return template.render(
            problem_description=problem_description,
            structured_problem_context=context.format_for_prompt(),
            knowledge_context=knowledge,
            **values,
        )

    def render_test_generation_prompt(
        self,
        problem_description: str,
        provided_test_code: str | None = None,
        verify_direction: str | None = None,
    ) -> str:
        """
        Render the test generation prompt.

        Args:
            problem_description: Description of the problem to generate tests for
            provided_test_code: Optional reference test code provided by user
            verify_direction: Optional explicit verification contract.
                ``forward`` renders the forward-only variant used by KernelBench
                scoring (no backward/gradient comparison).

        Returns:
            Rendered prompt string
        """
        return self._catalog.render("test_generation", {
            "problem_description": problem_description,
            "provided_test_code": provided_test_code,
            "device_string": self.target_platform.device_string,
            "verify_direction": verify_direction,
            "forward_only": verify_direction == "forward",
        })

    def render_kernel_generation_prompt(
        self,
        problem_description: str,
        test_code: str,
        triton_guidelines: str | None = None,
        no_cusolver: bool = False,
    ) -> str:
        """
        Render the kernel generation prompt.

        Args:
            problem_description: Description of the kernel to generate
            test_code: Test code that the kernel must pass
            triton_guidelines: Optional guidelines (if None, loads from template)
            no_cusolver: If True, disables cuSolver library usage

        Returns:
            Rendered prompt string
        """
        return self._render_kernel_prompt(
            "generation", problem_description,
            test_code=test_code,
            triton_guidelines=triton_guidelines,
            no_cusolver=no_cusolver,
        )

    def render_kernel_refinement_prompt(
        self,
        problem_description: str,
        test_code: str,
        kernel_code: str,
        error_info: dict[str, str],
        history_context: str | None = None,
        triton_guidelines: str | None = None,
        no_cusolver: bool = False,
    ) -> str:
        """
        Render the kernel refinement prompt.

        Args:
            problem_description: Description of the problem
            test_code: Test code that the kernel must pass
            kernel_code: Current kernel implementation
            error_info: Dictionary with error information (stdout, stderr)
            history_context: Optional context from previous attempts
            triton_guidelines: Optional guidelines (if None, loads from template)
            no_cusolver: If True, disables cuSolver library usage

        Returns:
            Rendered prompt string
        """
        return self._render_kernel_prompt(
            "refinement", problem_description,
            test_code=test_code,
            kernel_code=kernel_code,
            error_info=error_info,
            history_context=history_context,
            triton_guidelines=triton_guidelines,
            no_cusolver=no_cusolver,
        )

    def render_kernel_optimization_prompt(
        self,
        problem_description: str,
        kernel_code: str,
        gpu_specs: dict,
        roofline: dict,
        category: str,
        summary: str,
        reasoning: str,
        root_cause: dict,
        recommended_fix: dict,
        pytorch_baseline_ms: float | None = None,
        current_best_ms: float | None = None,
        error_feedback: str | None = None,
        recent_attempts: list | None = None,
        reflexions: list | None = None,
        rag_context: str | None = None,
    ) -> str:
        """
        Render the kernel optimization prompt.

        Args:
            problem_description: Description of the problem
            kernel_code: Current kernel implementation
            gpu_specs: GPU hardware specifications dict
            roofline: Roofline analysis result dict with keys:
                bottleneck, compute_sol_pct, memory_sol_pct, efficiency_pct,
                headroom_pct, at_roofline, uses_tensor_cores, warnings
            category: Bottleneck category ("memory", "compute", "underutilized")
            summary: One-line bottleneck summary
            reasoning: Explanation citing metrics
            root_cause: Single root cause dict {"cause": "...", "evidence": [...]}
            recommended_fix: Single fix dict {"fix": "...", "rationale": "..."}
            pytorch_baseline_ms: PyTorch Eager baseline time in ms
            current_best_ms: Current best kernel time in ms (for iterative opt)
            error_feedback: Error message from previous failed attempt
            recent_attempts: List of recent OptimizationAttempt objects for history
            reflexions: List of Reflexion objects for self-reflection analysis
            rag_context: Optional RAG-retrieved context with optimization patterns and code examples

        Returns:
            Rendered prompt string
        """
        inputs = OptimizationPromptInputs(
            kernel_code, gpu_specs, roofline,
            BottleneckFocus(category, summary, reasoning, root_cause, recommended_fix),
            pytorch_baseline_ms, current_best_ms, error_feedback, recent_attempts, reflexions, rag_context,
        )
        return self._render_kernel_prompt("optimization", problem_description, **inputs.template_fields())

    def render_reflexion_prompt(self, attempt) -> str:
        """
        Render the reflexion prompt for analyzing an optimization attempt.

        Args:
            attempt: OptimizationAttempt object with attempt details

        Returns:
            Rendered prompt string for reflexion generation
        """
        template = self.templates.get("reflexion_prompt")
        if template is None:
            return self._inline_reflexion_prompt(attempt)
        return template.render(attempt=attempt)

    def _inline_reflexion_prompt(self, attempt) -> str:
        """Generate inline reflexion prompt when template is not available."""
        config_str = format_configuration(attempt.config_changes or {}) or "no changes"

        return f"""Analyze this kernel optimization attempt and generate a self-reflection.

## Attempt Details
- Round: {attempt.round_num}
- Bottleneck: {attempt.bottleneck_category}
- Root Cause: {attempt.root_cause}
- Fix Applied: {attempt.recommended_fix}
- Config: {config_str}

## Results
- Performance: {attempt.time_before_ms:.4f}ms → {attempt.time_after_ms:.4f}ms
- Improvement: {attempt.improvement_pct:+.1f}%
- NCU SOL: Compute {attempt.compute_sol_pct:.1f}%, Memory {attempt.memory_sol_pct:.1f}%
- Passed: {attempt.passed_verification}
- Remeasured parent: {getattr(attempt, 'evidence_baseline_ms', None)}ms
- Parent windows: {getattr(attempt, 'baseline_samples_ms', [])}
- Candidate windows: {getattr(attempt, 'kernel_samples_ms', [])}
- Selected by worker: {attempt.is_improvement}

Parent comparison and incumbent ranking are separate observations. Include an
optional claims list (at most four entries), each with text, claim_type,
predicate and conditions (object). Types/predicates are:
performance_recommendation/candidate_improves_parent;
performance_warning/candidate_does_not_improve_parent;
correctness_constraint/candidate_passes_correctness or candidate_fails_correctness;
unclassified/unknown. Limit claims to the applied change and observed contract.
Do not infer evidence from worker selection or claim statistically proven gains.
Use an empty claims list when no bounded statement is supported.
Conditions may use hardware, architecture, dtype/dtypes, layout, direction,
rank and shape only when supplied facts support them. Lists mean allowed values;
shape dimensions may be null or inclusive min/max objects. Use {{}} when no
explicit condition is supported; the program still restricts evidence to its
observed domain. Put free-form applicability explanations in reasoning, not conditions.

Respond with JSON containing:
{{
    "was_diagnosis_correct": true/false,
    "was_fix_effective": true/false,
    "expected_outcome": "what you expected to happen",
    "actual_outcome": "what actually happened",
    "reasoning": "why the fix worked or didn't work",
    "lessons": ["lesson 1", "lesson 2"],
    "claims": [],
    "avoid_patterns": ["pattern to avoid"],
    "try_patterns": ["pattern to try next"]
}}"""

    def render_triton_guidelines(self) -> str:
        """
        Render the Triton guidelines.

        Returns:
            Rendered guidelines string
        """
        return self._catalog.render("triton_guidelines", {})

    def get_template(self, template_name: str) -> Template:
        """
        Get a template by name for custom rendering.

        Args:
            template_name: Name of the template to get

        Returns:
            Jinja2 Template object
        """
        return self._catalog.lookup(template_name, checked=True)

    def render_custom_template(self, template_name: str, **kwargs) -> str:
        """
        Render a custom template with provided variables.

        Args:
            template_name: Name of the template to render
            **kwargs: Variables to pass to the template

        Returns:
            Rendered template string
        """
        return self._catalog.render(template_name, kwargs, checked=True)

    def list_templates(self) -> list[str]:
        """
        List all available templates.

        Returns:
            List of template names
        """
        return list(self.templates)

    def add_template(self, template_name: str, template_content: str):
        """
        Add a new template from string content.

        Args:
            template_name: Name for the new template
            template_content: Jinja2 template content
        """
        self._catalog.add_source(template_name, template_content)

    def reload_templates(self):
        """Reload all templates from disk."""
        self._catalog.reload()
