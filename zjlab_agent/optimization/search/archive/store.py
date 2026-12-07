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

"""Protocol for program database storage.

The program database provides persistent storage for kernel programs
discovered during optimization. This enables:

- Resume: Continue optimization runs after interruption
- History: Track what was tried and what worked/failed
- Learning: Use past attempts to guide future exploration
- Analysis: Understand optimization trajectories post-hoc

Thread/process safety:
- Only the main optimization loop should write to the store
- Workers return results via queue; manager calls add_program()
"""

from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Set
import random
from typing import Protocol

from zjlab_agent.optimization.search.archive.models import ProgramEntry, program_runtime


def find_program(
    program_id: str, records: Mapping[str, ProgramEntry] | Iterable[ProgramEntry],
) -> ProgramEntry | None:
    if isinstance(records, Mapping):
        return records.get(program_id)
    return next((record for record in records if record.program_id == program_id), None)


def _volatile_snapshot(self) -> None:
    """A volatile store has no snapshot to write or restore."""
    return None


class ProgramDatabase(Protocol):
    """Interface for storing and querying optimization programs.

    Implementations must provide:
    - add_program(): Store a new program entry
    - get_program(): Retrieve a program by ID
    - get_top_k(): Get best performers for parent selection
    - get_all(): Get all programs, optionally filtered
    - sample_inspirations(): Sample diverse programs for few-shot prompting
    - save() / load(): Persist and restore state
    - count(): Count total programs
    """

    @abstractmethod
    def add_program(self, entry: ProgramEntry) -> str:
        """Add a program to the database.

        Args:
            entry: The program entry to add

        Returns:
            The program ID
        """
        raise NotImplementedError("A program store must implement entry insertion")

    def get_program(self, program_id: str) -> ProgramEntry | None:
        """Get a program by its ID.

        Args:
            program_id: The ID of the program to retrieve

        Returns:
            The program entry, or None if not found
        """
        return find_program(program_id, self.get_all())

    def get_top_k(self, k: int, problem_id: str | None = None) -> list[ProgramEntry]:
        """Get the top-k programs by performance (lowest time_ms first).

        Args:
            k: Number of programs to return
            problem_id: Optional filter by problem ID

        Returns:
            List of top-k program entries sorted by time_ms ascending
        """
        return rank_programs(self.get_all(problem_id))[:k]

    @abstractmethod
    def get_all(self, problem_id: str | None = None) -> list[ProgramEntry]:
        """Get all programs, optionally filtered by problem.

        Args:
            problem_id: Optional filter by problem ID

        Returns:
            List of all matching program entries
        """
        raise NotImplementedError("A program store must implement entry enumeration")

    def sample_inspirations(
        self,
        n: int,
        exclude_ids: list[str] | None = None,
        problem_id: str | None = None,
    ) -> list[ProgramEntry]:
        """Sample diverse inspirations for few-shot prompting.

        Args:
            n: Number of inspirations to sample
            exclude_ids: Program IDs to exclude from sampling
            problem_id: Optional filter by problem ID

        Returns:
            List of sampled program entries
        """
        return sample_programs(self.get_all(problem_id), n, exclude_ids)

    save = _volatile_snapshot
    load = _volatile_snapshot

    def count(self, problem_id: str | None = None) -> int:
        """Count programs in the database.

        Args:
            problem_id: Optional filter by problem ID

        Returns:
            Number of programs
        """
        return len(self.get_all(problem_id))


class ProgramIndex(ProgramDatabase):
    """Store and query programs by ID in insertion order."""

    def __init__(self, entries: dict[str, ProgramEntry]) -> None:
        self.entries = entries

    def insert(self, entry: ProgramEntry) -> str:
        key = entry.program_id
        self.entries[key] = entry
        return key

    add_program = insert

    def merge(self, entries: Iterable[ProgramEntry]) -> None:
        """Index a batch only after all entries have been decoded."""
        pending = {entry.program_id: entry for entry in entries}
        self.entries.update(pending)

    def get_program(self, program_id: str) -> ProgramEntry | None:
        """Read directly from the index used for insertion and replay."""
        return find_program(program_id, self.entries)

    lookup = get_program

    def select(
        self, problem_id: str | None, *, excluded: Set[str] = frozenset()
    ) -> Iterator[ProgramEntry]:
        for entry in self.entries.values():
            if (problem_id is None or entry.problem_id == problem_id) and (
                not excluded or entry.program_id not in excluded
            ):
                yield entry

    def get_all(self, problem_id: str | None = None) -> list[ProgramEntry]:
        return list(self.select(problem_id or None))

    def sample_inspirations(
        self, n: int, exclude_ids: list[str] | None = None, problem_id: str | None = None,
    ) -> list[ProgramEntry]:
        return sample_programs(self.select(problem_id), n, exclude_ids)

    def count(self, problem_id: str | None = None) -> int:
        return sum(1 for _ in self.select(problem_id)) if problem_id else len(self.entries)


def rank_programs(entries: Iterable[ProgramEntry]) -> list[ProgramEntry]:
    """Rank by runtime and keep insertion order for equal timings."""
    return sorted(entries, key=program_runtime)


def sample_programs(
    entries: Iterable[ProgramEntry], limit: int, exclude_ids: Iterable[str] | None = None,
) -> list[ProgramEntry]:
    if limit < 0:
        raise ValueError("Number of inspirations cannot be negative")
    if limit == 0:
        return []
    excluded = set(exclude_ids or ())
    eligible = [entry for entry in entries if entry.program_id not in excluded]
    if len(eligible) <= limit:
        return eligible

    deterministic = limit // 2
    reserved = rank_programs(eligible)[:deterministic + 1]
    # The historical sampler reserves one more leader than it returns.
    withheld = {entry.program_id for entry in reserved}
    others = [entry for entry in eligible if entry.program_id not in withheld]
    count = min(limit - len(reserved), len(others))
    return reserved[:deterministic] + random.sample(others, count)
