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

"""Data models for the optimization program database.

This module defines the core data structures used to track kernel programs
and their performance metrics throughout the optimization process.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from zjlab_agent.optimization.round_contracts import WorkerOutcome


@dataclass
class ProgramMetrics:
    """Performance metrics for a program."""

    time_ms: float


@dataclass
class ProgramEntry:
    """A program in the database with metadata."""

    program_id: str
    kernel_code: str
    metrics: ProgramMetrics

    # Lineage
    problem_id: str
    parent_id: str | None = None
    generation: int = 0

    # Normalized-PTX fingerprint used for dedup at beam selection time.
    # ``None`` when PTX capture failed — such entries are treated as
    # singletons (never merged with anything else) by the dedup step.
    ptx_hash: str | None = None

    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)

    @classmethod
    def seed(
        cls, program_id: str, kernel_code: str, problem_id: str, *, time_ms: float = float("inf"),
    ) -> "ProgramEntry":
        """Create a starting entry for a fresh or reverified kernel."""
        return cls(program_id, kernel_code, ProgramMetrics(time_ms=time_ms), problem_id)

    def __repr__(self) -> str:
        return format_history_repr(
            "ProgramEntry", id=self.program_id, time=format_runtime_ms(program_runtime(self)),
            gen=self.generation, parent=self.parent_id,
        )


def program_result_row(entry: ProgramEntry) -> dict[str, Any]:
    """Expose the fields included in the optimization result."""
    return {
        "kernel_code": entry.kernel_code,
        "time_ms": program_runtime(entry),
        "generation": entry.generation,
        "program_id": entry.program_id,
    }


def format_history_repr(kind: str, **fields: object) -> str:
    details = ", ".join(f"{name}={value}" for name, value in fields.items())
    return f"{kind}({details})"


def program_runtime(entry: ProgramEntry) -> float:
    """Return the measured latency used for search ranking."""
    return entry.metrics.time_ms


def format_runtime_ms(time_ms: float, *, include_unit: bool = True) -> str:
    """Use the same precision for search history, prompts and progress."""
    unit = "ms" if include_unit else ""
    return f"{time_ms:.4f}{unit}"


def verified_program_entry(
    result: WorkerOutcome,
    round_num: int,
    problem_id: str | None,
    *,
    parent_id: str | None,
    ptx_hash: str | None = None,
) -> ProgramEntry:
    """Record a successful search worker outcome using the existing IDs."""
    return ProgramEntry(
        program_id=f"r{round_num}_w{result['worker_id']}",
        kernel_code=result["kernel_code"],
        metrics=ProgramMetrics(time_ms=result["time_ms"]),
        problem_id=problem_id,
        parent_id=parent_id,
        generation=round_num,
        ptx_hash=ptx_hash,
    )
