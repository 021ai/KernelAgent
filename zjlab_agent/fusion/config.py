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

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from zjlab_agent.targets.devices import DEFAULT_PLATFORM, PlatformTarget


@dataclass(eq=False, repr=False)
class PipelineOptions:
    extract_model: str
    dispatch_model: str | None
    compose_model: str
    workers: int
    max_iters: int
    llm_timeout_s: int
    run_timeout_s: int
    compose_max_iters: int
    verify: bool
    dispatch_jobs: int | str

    def pipeline_arguments(self) -> dict:
        return {field.name: getattr(self, field.name) for field in fields(PipelineOptions)}


    def extraction_arguments(self) -> dict[str, Any]:
        return {
            "model_name": self.extract_model,
            "workers": self.workers,
            "max_iters": self.max_iters,
            "llm_timeout_s": self.llm_timeout_s,
            "run_timeout_s": self.run_timeout_s,
        }

    def dispatch_model_for(self, problem_path: Path) -> str:
        if self.dispatch_model is not None:
            return self.dispatch_model
        problem_location = problem_path.as_posix()
        advanced_level = any(f"level{level}/" in problem_location for level in (2, 3))
        return "gpt-5" if advanced_level else "o4-mini"


@dataclass(eq=False, repr=False)
class RoutingOptions(PipelineOptions):
    ka_model: str | None
    ka_num_workers: int
    ka_max_rounds: int
    ka_high_reasoning: bool
    router_model: str | None
    router_high_reasoning: bool
    router_temperature: float
    router_max_tokens: int

    def generator_arguments(self) -> dict[str, Any]:
        return {
            "num_workers": self.ka_num_workers,
            "max_rounds": self.ka_max_rounds,
            "model_name": self.ka_model,
            "high_reasoning_effort": self.ka_high_reasoning,
        }

    def advisor_arguments(self) -> dict[str, Any]:
        options = {"max_tokens": self.router_max_tokens, "temperature": self.router_temperature}
        if self.router_high_reasoning:
            options["high_reasoning_effort"] = True
        return options


@dataclass
class OrchestratorConfig(PlatformTarget):
    problem_path: Path
    model: str
    workers: int = 4
    max_iters: int = 10
    llm_timeout_s: int = 120
    run_timeout_s: int = 180
    stream_mode: str = "all"  # all|winner|none
    store_responses: bool = False
    isolated: bool = False
    deny_network: bool = False
    enable_reasoning_extras: bool = True
    target_platform: str = DEFAULT_PLATFORM

    @classmethod
    def for_winner(
        cls,
        *,
        problem_path: Path,
        model: str,
        workers: int,
        max_iters: int,
        llm_timeout_s: int,
        run_timeout_s: int,
        target_platform: str,
        enable_reasoning_extras: bool = True,
    ) -> OrchestratorConfig:
        """Use the shared defaults for runs that consume the winning artifact."""
        return cls(
            problem_path=problem_path,
            model=model,
            workers=workers,
            max_iters=max_iters,
            llm_timeout_s=llm_timeout_s,
            run_timeout_s=run_timeout_s,
            stream_mode="winner",
            enable_reasoning_extras=enable_reasoning_extras,
            target_platform=target_platform,
        )

    def metadata(self) -> dict:
        fields = asdict(self)
        fields.update(problem_path=str(self.problem_path))
        return fields

    def to_json(self) -> str:
        return json.dumps(self.metadata(), indent=2)


@dataclass
class OrchestratorState:
    run_id: str
    run_dir: Path
    started_ts: float


@dataclass
class WorkerConfig(PlatformTarget):
    run_id: str
    worker_id: str
    variant_index: int
    model: str
    max_iters: int
    llm_timeout_s: int
    run_timeout_s: int
    store_responses: bool
    isolated: bool
    deny_network: bool
    enable_reasoning_extras: bool
    stream_dir: Path
    workspace_dir: Path
    shared_digests_dir: Path
    target_platform: str = DEFAULT_PLATFORM

    @classmethod
    def for_run(
        cls,
        source: OrchestratorConfig,
        index: int,
        *,
        run_dir: Path,
        workers_dir: Path,
        orchestrator_dir: Path,
        target_platform: str,
    ) -> WorkerConfig:
        worker_id = f"worker_{index + 1:02d}"
        shared = {
            name: getattr(source, name)
            for name in (
                "model", "max_iters", "llm_timeout_s", "run_timeout_s",
                "store_responses", "isolated", "deny_network", "enable_reasoning_extras",
            )
        }
        return cls(
            **shared,
            run_id=run_dir.name,
            worker_id=worker_id,
            variant_index=index % 4,
            stream_dir=orchestrator_dir / "stream.log",
            workspace_dir=workers_dir / worker_id,
            shared_digests_dir=run_dir / "shared" / "digests",
            target_platform=target_platform,
        )


@dataclass
class ResultSummary:
    run_id: str
    winner_worker_id: str | None
    artifact_path: str | None
    reason: str
