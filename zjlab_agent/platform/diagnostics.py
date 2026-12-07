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

"""Platform-neutral diagnostics for normalized metrics and kernel knowledge."""

from __future__ import annotations

import logging
from functools import cached_property
from pathlib import Path
from typing import Any, TYPE_CHECKING

from zjlab_agent.diagnostics.advice.bottleneck_analyzer import (
    BottleneckWorkflow, DiagnosisInputs, DiagnosisRequest,
)
from zjlab_agent.diagnostics.roofline.ncu_roofline import RooflineAnalyzer, RooflineSettings

from .interfaces import BottleneckAnalyzerBase, KnowledgeResult, RAGPrescriberBase, RooflineAnalyzerBase

if TYPE_CHECKING:
    from zjlab_agent.knowledge.graph.base import OptNode


class UtilizationRooflineAnalyzer(RooflineAnalyzerBase):
    """Interpret the normalized utilization metrics emitted by each profiler."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        roofline_config: Any | None = None,
    ) -> None:
        self._roofline_settings = RooflineSettings(logger=logger, config=roofline_config)

    def _create_analyzer(self) -> RooflineAnalyzer:
        return self._roofline_settings.create()


class OptimizationRAGPrescriber(RAGPrescriberBase):
    """Retrieve optimization examples without loading embedding resources at import."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        database_path: Path | None = None,
    ) -> None:
        self._options: dict[str, Any] = {"logger": logger}
        if database_path is not None:
            self._options["database_path"] = database_path

    @cached_property
    def _delegate(self) -> Any:
        from zjlab_agent.diagnostics.advice.knowledge_retrieval import RAGPrescriber

        return RAGPrescriber(**self._options)

    def retrieve(self, query: str) -> KnowledgeResult[dict[OptNode, float]]:
        return self._delegate.retrieve(query)

    def build_context(self, opt_node: OptNode | None, **kwargs: Any) -> str:
        if opt_node is None:
            return ""
        from zjlab_agent.diagnostics.advice.knowledge_retrieval import render_knowledge_context

        return render_knowledge_context(opt_node, logger=self._options["logger"], **kwargs)


class PlatformBottleneckAnalyzer(BottleneckWorkflow, BottleneckAnalyzerBase):
    """Connect normalized measurements to a lazily constructed LLM analyzer."""

    def __init__(
        self, *, logger: logging.Logger, log_dir: Path | None, openai_model: str,
        gpu_name: str | None, roofline_config: Any | None, num_bottlenecks: int,
    ):
        self.logger = logger
        self.log_dir = log_dir
        self.openai_model = openai_model
        self.gpu_name = gpu_name
        self.num_bottlenecks = num_bottlenecks
        self.roofline = UtilizationRooflineAnalyzer(logger=logger, roofline_config=roofline_config)

    def _resolve_dependencies(self) -> tuple[Any, dict[str, Any]]:
        raise NotImplementedError

    @cached_property
    def _platform_request(self) -> DiagnosisRequest:
        provider, specs = self._resolve_dependencies()
        return DiagnosisInputs(
            num_bottlenecks=self.num_bottlenecks,
            num_causes=2,
            num_fixes=1,
            provider=provider,
            model=self.openai_model,
            gpu_specs=specs,
            logs_dir=self.log_dir,
            logger=self.logger,
            enable_debug=True,
        ).request()

    def _request(self) -> DiagnosisRequest:
        return self._platform_request

    @cached_property
    def _default_prompt_roofline(self) -> RooflineAnalyzer:
        return RooflineSettings(logger=self._platform_request.logger).create()

    def _prompt_roofline(self) -> RooflineAnalyzer:
        # Backend-configured stop behavior remains on the public roofline analyzer.
        return self._default_prompt_roofline
