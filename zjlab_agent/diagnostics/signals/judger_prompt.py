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

"""
Bottleneck Analysis Prompt Builder

Provides prompt templates and parsing utilities for LLM-based bottleneck analysis
of NCU profiling metrics.

Bottleneck Categories:
- memory: Memory bandwidth is the limiting factor
- compute: Compute throughput is the limiting factor
- underutilized: Neither saturated (<60% both), indicating stalls/occupancy issues

Metric definitions are in metric_schema.py.
"""

from typing import Any

from zjlab_agent.diagnostics.signals.bottleneck_results import (
    BOTTLENECK_CATEGORIES as BOTTLENECK_CATEGORIES,
    BottleneckResult as BottleneckResult,
    _parse_bottleneck_list as _parse_bottleneck_list,
    parse_bottleneck_response as parse_bottleneck_response,
)
from zjlab_agent.diagnostics.signals.metric_schema import GPU_MEMORY_FIELDS, GPU_SPEC_FIELDS, NCU_METRIC_SECTIONS
from zjlab_agent.diagnostics.roofline.ncu_roofline import RooflineResult, roofline_prompt_fields


BOTTLENECK_PROMPT = """\
You are a GPU performance expert analyzing Triton kernel profiling data.

## Task
Analyze the NCU metrics and identify {num_bottlenecks} performance bottleneck(s). For each, classify as:
- **memory**: Memory bandwidth is the limiting factor
- **compute**: Compute throughput is the limiting factor
- **underutilized**: Neither saturated (<60% both), indicating stalls/occupancy issues

## GPU Specifications
{gpu_specs}

## Roofline Analysis
- Bottleneck: {roofline_bottleneck}
- Compute SOL: {compute_sol:.1f}%
- Memory SOL: {memory_sol:.1f}%
- Efficiency: {efficiency:.1f}%
- Headroom: {headroom:.1f}%
- At Roofline: {at_roofline}
- Tensor Cores: {uses_tc}
- Warnings: {roofline_warnings}

## NCU Metrics
{ncu_metrics}

## Kernel Code
```python
{kernel_code}
```

## Output (JSON array, no markdown fence)
[
    {{
        "category": "memory" | "compute" | "underutilized",
        "summary": "One-line summary",
        "reasoning": "Explanation citing metrics",
        "root_causes": [
            {{
                "cause": "Description",
                "evidence": [{{"metric": "name", "value": 0.0, "interpretation": "meaning"}}],
                "fixes": [
                    {{"fix": "Actionable instruction", "rationale": "Why"}}
                ]
            }}
        ]
    }}
]

Requirements:
- Provide exactly {num_bottlenecks} bottleneck analysis object(s) in the array.
- Order by importance (most critical first).
- Each bottleneck should have exactly {num_causes} root cause(s), each with {num_fixes} fix(es).
- Keep summaries and reasoning concise and grounded in the provided metrics.
"""


# =============================================================================
# Prompt Building
# =============================================================================


def _fmt_value(v: Any) -> str:
    """Format a value for display in prompts."""
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _render_metric_fields(
    values: dict[str, Any], fields: list[tuple[str, str, str]], prefix: str
) -> list[str]:
    return [
        f"{prefix}{label}: {_fmt_value(value)}{unit}"
        for label, key, unit in fields
        if (value := values.get(key)) is not None
    ]


def _format_gpu_specs(gpu_specs: dict[str, Any]) -> str:
    """Format GPU specifications using metric_schema definitions."""
    lines = _render_metric_fields(gpu_specs, GPU_SPEC_FIELDS, "- ")

    for label, size_key, type_key, unit in GPU_MEMORY_FIELDS:
        size = gpu_specs.get(size_key)
        mem_type = gpu_specs.get(type_key, "")
        if size is not None:
            type_str = f" {mem_type}" if mem_type else ""
            lines.append(f"- {label}: {_fmt_value(size)}{unit}{type_str}")

    return "\n".join(lines) if lines else "N/A"


def _format_ncu_metrics(ncu_metrics: dict[str, Any]) -> str:
    """Format NCU metrics grouped by section using metric_schema definitions."""
    lines = []

    for section_name, metric_defs in NCU_METRIC_SECTIONS.items():
        section_lines = _render_metric_fields(ncu_metrics, metric_defs, "  - ")

        if section_lines:
            lines.append(f"### {section_name}")
            lines.extend(section_lines)

    schema_keys = {key for section in NCU_METRIC_SECTIONS.values() for _, key, _ in section}
    other_keys = sorted(set(ncu_metrics.keys()) - schema_keys)
    if other_keys:
        lines.append("### Other Metrics")
        for key in other_keys:
            value = ncu_metrics[key]
            lines.append(f"  - {key}: {_fmt_value(value)}")

    return "\n".join(lines) if lines else "N/A"


def build_bottleneck_prompt(
    kernel_code: str,
    ncu_metrics: dict[str, Any],
    roofline: RooflineResult,
    gpu_specs: dict[str, Any],
    num_bottlenecks: int = 1,
    num_causes: int = 2,
    num_fixes: int = 1,
) -> str:
    """Build the bottleneck analysis prompt for the LLM.

    Args:
        kernel_code: The Triton kernel source code.
        ncu_metrics: NCU profiling metrics dictionary.
        roofline: Roofline analysis result.
        gpu_specs: GPU hardware specifications.
        num_bottlenecks: Number of bottlenecks to request.
        num_causes: Number of root causes per bottleneck.
        num_fixes: Number of recommended fixes per root cause.

    Returns:
        Formatted prompt string for the LLM.
    """
    context = {
        "gpu_specs": _format_gpu_specs(gpu_specs),
        "ncu_metrics": _format_ncu_metrics(ncu_metrics),
        **roofline_prompt_fields(roofline),
    }
    return BOTTLENECK_PROMPT.format(
        **context, kernel_code=kernel_code, num_bottlenecks=num_bottlenecks,
        num_causes=num_causes, num_fixes=num_fixes,
    )
