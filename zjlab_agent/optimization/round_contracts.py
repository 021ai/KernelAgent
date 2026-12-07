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

"""Round contracts shared by search, dispatch and optimization workers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from zjlab_agent.optimization.search.archive.models import ProgramEntry


@dataclass(frozen=True)
class RoundBudget:
    """Count completed search rounds against the inclusive limit."""

    max_rounds: int

    def rounds(self) -> range:
        return range(1, self.max_rounds + 1)

    def exhausted(self, completed: int) -> bool:
        return completed >= self.max_rounds


class _CandidateParent(TypedDict):
    parent: ProgramEntry | None
    bottleneck_id: int


class CandidateRequest(_CandidateParent, total=False):
    inspirations: list[ProgramEntry]
    kernel_rank: int
    openai_model: str | None
    sample_idx: int
    baseline_metrics: dict[str, Any] | None


class WorkerOutcome(TypedDict, total=False):
    worker_id: int
    success: bool
    kernel_code: str | None
    time_ms: float
    parent_id: str | None
    openai_model: str | None
    ptx_hash: str | None
    attempt: dict[str, Any] | None
    attempt_kernel_code: str | None
    reflexion: dict[str, Any] | None
    hardware: str
    architecture: str
    error: str
    traceback: str
