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

"""Greedy optimization strategy.

Simple single-best optimization that always explores from the current
best kernel with one worker. Includes early termination when improvement
plateaus.
"""

import logging
from collections.abc import Sequence

from zjlab_agent.optimization.round_contracts import CandidateRequest, WorkerOutcome

from zjlab_agent.optimization.search.archive.models import ProgramEntry, format_runtime_ms, program_runtime
from zjlab_agent.optimization.search.archive.store import ProgramDatabase
from zjlab_agent.optimization.search.round_feedback import successful_workers
from zjlab_agent.optimization.search.policies.recorded import RecordedSearch


class GreedyStrategy(RecordedSearch):
    """Greedy single-best optimization strategy.

    Always optimizes from the current best kernel using a single worker.
    Terminates early if no improvement for several consecutive rounds.
    """

    @property
    def num_workers_needed(self) -> int:
        return len(self._bottleneck_ids)

    _bottleneck_ids = (1,)

    def __init__(
        self,
        database: ProgramDatabase | None = None,
        max_no_improvement: int = 5,
        logger: logging.Logger | None = None,
    ):
        """Initialize greedy strategy.

        Args:
            database: Optional program database for persistence
            max_no_improvement: Stop after this many rounds without improvement
            logger: Optional logger
        """
        super().__init__(database, logger)
        self.best_program: ProgramEntry | None = None
        self.no_improvement_count: int = 0
        self.max_no_improvement: int = max_no_improvement

    def initialize(self, initial_program: ProgramEntry) -> None:
        """Initialize with starting program.

        Args:
            initial_program: The initial kernel to start optimization from
        """
        super().initialize(initial_program)
        self.best_program = initial_program
        self.no_improvement_count = 0
        self.logger.info("GreedyStrategy initialized with %d worker", self.num_workers_needed)

    def select_candidates(self, round_num: int) -> list[CandidateRequest]:
        """Select the single candidate (current best).

        Args:
            round_num: Current round number

        Returns:
            List with single candidate spec
        """
        parent = self.get_best_program()
        return [
            {"parent": parent, "inspirations": [], "bottleneck_id": direction}
            for direction in self._bottleneck_ids
        ]

    def update_with_results(
        self, results: Sequence[WorkerOutcome], round_num: int
    ) -> None:
        """Update best program if worker improved.

        Args:
            results: Worker results (single result expected)
            round_num: Current round number
        """
        for result in successful_workers(results):
            incumbent = self.get_best_program()
            entry = self.record_verified(
                result, round_num, parent_id=incumbent.program_id if incumbent else None,
            )
            self._consider_result(entry, incumbent)
        self.save_round()

    def _consider_result(self, entry: ProgramEntry, incumbent: ProgramEntry | None) -> None:
        runtime = program_runtime(entry)
        if incumbent is None or runtime < program_runtime(incumbent):
            improvement = 0
            if incumbent is not None:
                before = program_runtime(incumbent)
                improvement = (before - runtime) / before * 100
            self.logger.info(
                "New best: %s (%.1f%% improvement)", format_runtime_ms(runtime), improvement,
            )
            self.best_program = entry
            self.no_improvement_count = 0
            return

        self.no_improvement_count += 1
        self.logger.info(
            "No improvement (%d/%d)", self.no_improvement_count, self.max_no_improvement
        )

    def _retained_programs(self) -> tuple[ProgramEntry, ...]:
        return (self.best_program,) if self.best_program is not None else ()

    def _early_stop_reason(self) -> str | None:
        if self.no_improvement_count >= self.max_no_improvement:
            return f"Early termination: no improvement for {self.max_no_improvement} rounds"
        return None
