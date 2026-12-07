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
Roofline Analysis Module using NCU SOL (Speed of Light) Metrics.

This module uses NCU's built-in SOL metrics to determine kernel efficiency
relative to hardware limits

NCU SOL metrics directly measure how close performance is to peak:
- Compute SOL: SM throughput as % of peak
- Memory SOL: DRAM throughput as % of peak

Updated in January 2026
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from zjlab_agent.diagnostics.roofline.result_record import RooflineRecord, stop_decision


from zjlab_agent.diagnostics.signals.metric_schema import (
    COMPUTE_SOL_KEY,
    MEMORY_SOL_KEY,
    TENSOR_ACTIVE_KEY,
)


# NCU metrics needed for roofline analysis
# Note: The profiler (ncu_profiler.py) collects these and more metrics.
# This list documents the minimum required for roofline decisions.

NCU_ROOFLINE_METRICS = [
    # Primary SOL metrics (Speed of Light)
    MEMORY_SOL_KEY,  # Memory SOL
    COMPUTE_SOL_KEY,  # Compute SOL
    # Tensor core detection
    TENSOR_ACTIVE_KEY,
]


@dataclass
class RooflineConfig:
    """Configuration for roofline analysis."""

    threshold_pct: float = 95.0  # SOL % to consider at roofline
    early_stop: bool = True  # Stop optimization when at roofline
    convergence_rounds: int = 5  # Rounds without improvement to trigger stop
    min_improvement_pct: float = 0.1  # Minimum improvement to continue
    tensor_core_threshold: float = 5.0  # Min TC activity % to consider TC usage
    underutilized_threshold: float = 60.0  # Both SOL < this % = underutilized


@dataclass(frozen=True)
class RooflineSettings:
    """Construct an analyzer on demand with the caller's configuration."""

    logger: logging.Logger | None = None
    config: RooflineConfig | None = None

    def analysis_inputs(self) -> tuple[RooflineConfig, logging.Logger]:
        """Supply the defaults when an analysis session begins."""
        return self.config or RooflineConfig(), self.logger or logging.getLogger(__name__)

    def create(self) -> "RooflineAnalyzer":
        return RooflineAnalyzer(config=self.config, logger=self.logger)


@dataclass
class RooflineResult(RooflineRecord):
    """Result of roofline analysis using NCU SOL metrics."""

    # SOL metrics from NCU (primary)
    compute_sol_pct: float  # SM throughput as % of peak
    memory_sol_pct: float  # DRAM throughput as % of peak

    # Derived efficiency (max of compute/memory SOL)
    efficiency_pct: float  # Primary efficiency metric for decisions
    at_roofline: bool  # True if efficiency >= threshold_pct
    headroom_pct: float  # 100 - efficiency

    # Classification
    bottleneck: str  # "memory" | "compute" | "underutilized"
    uses_tensor_cores: bool  # Whether TC is active

    # Data quality
    warnings: list[str] = field(default_factory=list)


class EfficiencyHistory:
    """Track the samples used to decide whether SOL has converged."""

    def __init__(self) -> None:
        self._samples: list[float] = []

    def observe(self, efficiency: float) -> None:
        self._samples.append(efficiency)

    def spread(self, rounds: int) -> float | None:
        if len(self._samples) < rounds:
            return None
        window = self._samples[-rounds:]
        return max(window) - min(window)

    def reset(self) -> None:
        self._samples.clear()


@dataclass(frozen=True)
class UtilizationSample:
    compute: float
    memory: float
    tensor_cores: float

    @classmethod
    def from_metrics(cls, metrics: dict[str, Any]):
        return cls(*(metrics.get(key, 0) for key in (COMPUTE_SOL_KEY, MEMORY_SOL_KEY, TENSOR_ACTIVE_KEY)))

    def bottleneck(self, threshold: float) -> str:
        if all(value < threshold for value in (self.memory, self.compute)):
            return "underutilized"
        return "memory" if self.memory >= self.compute else "compute"


class RooflineAnalyzer:
    """Analyzes kernel performance using NCU SOL metrics."""

    def __init__(
        self,
        config: RooflineConfig | None = None,
        logger: logging.Logger | None = None,
    ):
        """
        Initialize the roofline analyzer.

        Args:
            config: Roofline configuration (defaults to RooflineConfig())
            logger: Logger instance
        """
        settings = RooflineSettings(logger=logger, config=config)
        self.config, self.logger = settings.analysis_inputs()
        self._history = EfficiencyHistory()

    def analyze(
        self,
        ncu_metrics: dict[str, Any],
    ) -> RooflineResult:
        """
        Analyze kernel performance using NCU SOL metrics.

        Args:
            ncu_metrics: NCU profiling metrics dictionary

        Returns:
            RooflineResult with SOL-based efficiency analysis
        """
        warnings: list[str] = []

        for key, label in ((COMPUTE_SOL_KEY, "Compute"), (MEMORY_SOL_KEY, "Memory")):
            if key not in ncu_metrics:
                warning = f"{label} SOL metric missing"
                self.logger.warning(f"{warning} from NCU data")
                warnings.append(warning)

        if len(warnings) == 2:
            return RooflineResult.unmeasured(
                warnings=("Analysis failed - no SOL metrics in NCU data",), zero=0,
            )

        sample = UtilizationSample.from_metrics(ncu_metrics)
        efficiency = max(sample.compute, sample.memory)
        return RooflineResult(
            compute_sol_pct=sample.compute,
            memory_sol_pct=sample.memory,
            efficiency_pct=efficiency,
            at_roofline=efficiency >= self.config.threshold_pct,
            headroom_pct=max(0, 100 - efficiency),
            bottleneck=sample.bottleneck(self.config.underutilized_threshold),
            uses_tensor_cores=sample.tensor_cores > self.config.tensor_core_threshold,
            warnings=warnings,
        )

    def should_stop(self, result: RooflineResult) -> tuple[bool, str]:
        """Stop at the configured roofline or when recent SOL has converged."""
        self._history.observe(result.efficiency_pct)
        config = self.config
        if config.early_stop and result.at_roofline:
            return stop_decision(f"At roofline ({result.efficiency_pct:.1f}% SOL >= {config.threshold_pct}%)")

        spread = self._history.spread(config.convergence_rounds)
        if spread is not None and spread < config.min_improvement_pct:
            return stop_decision(f"Converged (improvement {spread:.2f}% < {config.min_improvement_pct}%)")
        return stop_decision()

    def reset_history(self) -> None:
        self._history.reset()


def roofline_prompt_fields(result: RooflineResult) -> dict[str, Any]:
    return {
        "roofline_bottleneck": result.bottleneck,
        "compute_sol": result.compute_sol_pct,
        "memory_sol": result.memory_sol_pct,
        "efficiency": result.efficiency_pct,
        "headroom": result.headroom_pct,
        "at_roofline": "Yes" if result.at_roofline else "No",
        "uses_tc": "Yes" if result.uses_tensor_cores else "No",
        "roofline_warnings": "; ".join(result.warnings) or "None",
    }


def format_roofline_summary(result: RooflineResult) -> str:
    fields = roofline_prompt_fields(result)
    details = [
        "=== Roofline Analysis ===",
        "SOL Efficiency: {efficiency:.1f}%",
        "  Compute SOL: {compute_sol:.1f}%",
        "  Memory SOL:  {memory_sol:.1f}%",
        "  Bottleneck:  {roofline_bottleneck}",
        "  Tensor Cores: {uses_tc}",
        "",
        "Status: AT ROOFLINE" if result.at_roofline else "Headroom: {headroom:.1f}%",
    ]
    if result.warnings:
        details.append("Warnings: {roofline_warnings}")
    return "\n".join(details).format(**fields)
