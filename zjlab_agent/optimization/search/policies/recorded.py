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

"""Shared persistence for search policies that record verified workers."""

import logging
from collections.abc import Iterable

from zjlab_agent.optimization.round_contracts import WorkerOutcome

from zjlab_agent.optimization.search.archive.models import ProgramEntry, program_runtime, verified_program_entry
from zjlab_agent.optimization.search.archive.store import ProgramDatabase
from zjlab_agent.optimization.search.policies.strategy import SearchStrategy


class RecordedSearch(SearchStrategy):
    def __init__(self, database: ProgramDatabase | None, logger: logging.Logger | None):
        self.database = database
        self.logger = logger or logging.getLogger(type(self).__name__)
        self.problem_id: str | None = None

    def record_verified(
        self, result: WorkerOutcome, round_num: int, *, parent_id: str | None, ptx_hash: str | None = None
    ) -> ProgramEntry:
        entry = verified_program_entry(
            result, round_num, self.problem_id, parent_id=parent_id, ptx_hash=ptx_hash,
        )
        if self.database:
            self.database.add_program(entry)
        return entry

    def save_round(self) -> None:
        if self.database:
            self.database.save()

    def _retained_programs(self) -> Iterable[ProgramEntry]:
        return ()

    def get_best_program(self) -> ProgramEntry | None:
        """Select the incumbent from the programs retained by the strategy."""
        return min(self._retained_programs(), key=program_runtime, default=None)

    def _early_stop_reason(self) -> str | None:
        return None

    def should_terminate(self, round_num: int, max_rounds: int) -> bool:
        """Apply the strategy's early-stop rule and the shared round limit."""
        reason = self._early_stop_reason()
        if reason is None:
            return super().should_terminate(round_num, max_rounds)
        self.logger.info("%s", reason)
        return True
