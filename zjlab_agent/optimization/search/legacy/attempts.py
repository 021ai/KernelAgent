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

"""Compatibility for stores that use attempt records and prompt views."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, TYPE_CHECKING, TypeVar

from zjlab_agent.optimization.search.archive.models import format_history_repr, format_runtime_ms

if TYPE_CHECKING:
    from zjlab_agent.optimization.search.archive.models import ProgramEntry


class Outcome(Enum):
    """Result of an optimization attempt."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    FAILED = "failed"


_ATTEMPT_FIELDS = ("id", "kernel_code", "time_ms", "outcome", "created_at")


@dataclass
class AttemptRecord:
    """An optimization attempt in the legacy history format."""

    id: str
    kernel_code: str
    time_ms: float
    outcome: Outcome
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    parent_id: str | None = None

    def __repr__(self) -> str:
        runtime = format_runtime_ms(self.time_ms, include_unit=False)
        return format_history_repr(
            "AttemptRecord", id=self.id, time_ms=runtime, outcome=self.outcome.value,
        )

    def to_dict(self) -> dict:
        values = {name: getattr(self, name) for name in _ATTEMPT_FIELDS}
        values.update(
            outcome=self.outcome.value, created_at=self.created_at.isoformat(),
            parent_id=self.parent_id,
        )
        return values

    @staticmethod
    def from_dict(data: dict) -> "AttemptRecord":
        values = {name: data[name] for name in _ATTEMPT_FIELDS}
        values["outcome"] = Outcome(values["outcome"])
        values["created_at"] = datetime.fromisoformat(values["created_at"])
        return AttemptRecord(**values, parent_id=data.get("parent_id"))


class Mutator(Protocol):
    """Interface for building an optimization prompt."""

    @abstractmethod
    def build_prompt(self, parent: AttemptRecord) -> str:
        raise NotImplementedError("A mutation policy must render its parent prompt")


class _RecentAttempts(Protocol):
    def get_recent(self, limit: int) -> list[AttemptRecord]:
        ...


@dataclass(eq=False, repr=False)
class SimpleMutator(Mutator):
    """Render a candidate and recent attempts for a legacy store."""

    store: _RecentAttempts

    def build_prompt(self, parent: AttemptRecord) -> str:
        sections = [f"# Optimize this Triton kernel\nCurrent performance: {format_runtime_ms(parent.time_ms)}\n"]
        recent = self.store.get_recent(3)
        if recent:
            history = "".join(
                f"- [{item.outcome.value}] {format_runtime_ms(item.time_ms)}\n" for item in recent
            )
            sections.append("\n## Recent attempts:\n" + history)
        sections.append(f"\n## Kernel:\n```python\n{parent.kernel_code}\n```\n")
        return "".join(sections)


_Sample = TypeVar("_Sample", covariant=True)


class Sampler(Protocol[_Sample]):
    """Sample either attempt records or verified program entries."""

    def sample_parent(self) -> _Sample | None:
        return next(iter(self.get_top_inspirations(1)), None)

    @abstractmethod
    def get_top_inspirations(self, n: int) -> Sequence[_Sample]:
        raise NotImplementedError("A sampler must provide ranked inspirations")


@dataclass(eq=False, repr=False)
class BestSampler(Sampler["AttemptRecord | ProgramEntry"]):
    """Read the best entry through either supported store interface."""

    store: Any

    def sample_parent(self) -> AttemptRecord | ProgramEntry | None:
        get_best = getattr(self.store, "get_best", None)
        if get_best is not None:
            return get_best()
        return super().sample_parent()

    def get_top_inspirations(self, n: int) -> list[AttemptRecord | ProgramEntry]:
        """Return a detached snapshot of the store's ranked records."""
        ranked = self.store.get_top_k(n)
        return list(ranked)
