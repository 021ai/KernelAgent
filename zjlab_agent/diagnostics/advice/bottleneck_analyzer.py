# Copyright (c) Meta Platforms, Inc. and affiliates.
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
Bottleneck Analyzer - LLM-based NCU profiling analysis.

This module orchestrates LLM calls for bottleneck analysis using:
- judger_prompt.py: Prompt template, parsing, BottleneckResult dataclass
- ncu_roofline.py: Roofline analysis using NCU SOL metrics

Bottleneck Categories:
- memory: Memory bandwidth is the limiting factor
- compute: Compute throughput is the limiting factor
- underutilized: Neither saturated (<60% both), indicating stalls/occupancy issues
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any

from zjlab_agent.diagnostics.signals.judger_prompt import (
    BottleneckResult,
    build_bottleneck_prompt,
    parse_bottleneck_response,
)
from zjlab_agent.diagnostics.signals.profile_selection import primary_metrics
from zjlab_agent.diagnostics.roofline.ncu_roofline import RooflineAnalyzer, RooflineSettings
from zjlab_agent.diagnostics.roofline.result_record import RooflineRecord
from zjlab_agent.artifacts.source_files import save_debug_text
from utils.providers.base import BaseProvider


@dataclass(eq=False, repr=False)
class DiagnosisLimits:
    num_bottlenecks: int
    num_causes: int
    num_fixes: int

    def prompt_fields(self) -> dict[str, int]:
        return {field.name: getattr(self, field.name) for field in fields(DiagnosisLimits)}


@dataclass(frozen=True, repr=False)
class DiagnosisRequest:
    provider: BaseProvider
    model: str
    gpu_specs: dict[str, Any] | None
    logger: logging.Logger
    logs_dir: Path | None
    limits: dict[str, int]
    enable_debug: bool

    def save_exchange(self, round_num: int, prompt: str, response: str) -> None:
        if not self.enable_debug or not self.logs_dir:
            return
        for label, content in (("prompt", prompt), ("response", response)):
            path = self.logs_dir / f"round{round_num:03d}_bottleneck_{label}.txt"
            save_debug_text(path, content, self.logger)


@dataclass(eq=False, repr=False)
class DiagnosisInputs(DiagnosisLimits):
    """Bind the diagnostic model and limits before preparing its request."""

    provider: BaseProvider
    model: str
    gpu_specs: dict[str, Any] | None
    logs_dir: Path | None
    logger: logging.Logger
    enable_debug: bool

    def request(self) -> DiagnosisRequest:
        return DiagnosisRequest(
            self.provider, self.model, self.gpu_specs, self.logger,
            self.logs_dir, self.prompt_fields(), self.enable_debug,
        )


class BottleneckWorkflow:
    """Use the same prompt, model exchange and result decoding for every backend."""

    def _request(self) -> DiagnosisRequest:
        raise NotImplementedError

    def _prompt_roofline(self) -> RooflineAnalyzer:
        raise NotImplementedError

    def analyze(
        self,
        kernel_code: str,
        ncu_metrics: dict[str, Any],
        round_num: int = 0,
        roofline_result: RooflineRecord | None = None,
    ) -> list[BottleneckResult]:
        request = self._request()
        if roofline_result is None:
            roofline_result = self._prompt_roofline().analyze(primary_metrics(ncu_metrics))

        prompt = build_bottleneck_prompt(
            kernel_code=kernel_code,
            ncu_metrics=ncu_metrics,
            roofline=roofline_result,
            gpu_specs=request.gpu_specs,
            **request.limits,
        )
        response = request.provider.get_response(
            request.model, [{"role": "user", "content": prompt}], max_tokens=16384,
        ).content
        request.save_exchange(round_num, prompt, response)
        results = parse_bottleneck_response(response)
        if results:
            categories = [result.category for result in results]
            request.logger.info(f"[{round_num}] Bottlenecks: {', '.join(categories)}")
        else:
            request.logger.warning(f"[{round_num}] Failed to parse bottleneck response")
        return results


class BottleneckAnalyzer(DiagnosisInputs, BottleneckWorkflow):
    """LLM-based bottleneck analyzer using NCU metrics."""

    def __init__(
        self,
        provider: BaseProvider,
        model: str,
        gpu_specs: dict[str, Any],
        logs_dir: Path | None = None,
        logger: logging.Logger | None = None,
        num_bottlenecks: int = 1,
        num_causes: int = 2,
        num_fixes: int = 1,
        enable_debug: bool = True,
    ):
        """
        Initialize bottleneck analyzer.

        Args:
            provider: LLM provider instance
            model: Model name for LLM calls
            gpu_specs: GPU hardware specifications
            logs_dir: Directory for saving debug files
            logger: Logger instance
            num_bottlenecks: Number of bottlenecks to request from LLM
            num_causes: Number of root causes per bottleneck
            num_fixes: Number of recommended fixes per bottleneck
            enable_debug: Whether to save debug files (prompts/responses)
        """
        super().__init__(
            num_bottlenecks=num_bottlenecks,
            num_causes=num_causes,
            num_fixes=num_fixes,
            provider=provider,
            model=model,
            gpu_specs=gpu_specs,
            logs_dir=logs_dir,
            logger=logger or logging.getLogger(__name__),
            enable_debug=enable_debug,
        )
        self._roofline_settings = RooflineSettings(logger=logger)

    @cached_property
    def roofline(self) -> RooflineAnalyzer:
        return self._roofline_settings.create()

    def _request(self) -> DiagnosisRequest:
        return self.request()

    def _prompt_roofline(self) -> RooflineAnalyzer:
        return self.roofline
