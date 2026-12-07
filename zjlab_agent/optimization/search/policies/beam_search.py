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

"""Beam search optimization strategy.

Maintains top-N kernels and explores M bottlenecks per kernel each round,
optionally fanned out across K distinct LLMs and C independent samples per
prompt.  Total workers = P × M × K × C, where P is the number of beam
members expanded each round (defaults to all of them).
"""

import logging
from collections.abc import Sequence

from zjlab_agent.optimization.round_contracts import CandidateRequest, WorkerOutcome

from zjlab_agent.optimization.search.archive.models import ProgramEntry, format_runtime_ms, program_runtime
from zjlab_agent.optimization.search.archive.store import ProgramDatabase
from zjlab_agent.optimization.search.kernel_identity import fastest_by_ptx
from zjlab_agent.optimization.search.round_feedback import successful_workers
from zjlab_agent.optimization.search.policies.beam_dispatch import BeamExpansion
from zjlab_agent.optimization.search.policies.recorded import RecordedSearch


class BeamSearchStrategy(RecordedSearch, BeamExpansion):
    """Beam search strategy for kernel optimization.

    This strategy maintains a beam of top-performing kernels and explores
    multiple bottleneck directions for each.  Expansion can fan out across
    several dimensions for diversity:

    - ``num_top_kernels`` (N): beam width kept round-to-round.
    - ``num_expanding_parents`` (P): how many of those are expanded from
      each round (defaults to N).  Use ``P < N`` to concentrate expansion
      on the leaders while keeping a wider dedup buffer in the beam.
    - ``num_bottlenecks`` (M): bottleneck directions per parent.
    - ``models`` (K): LLM providers to fan across; each generates its own
      bottleneck analysis and rewrite.
    - ``samples_per_prompt`` (C): independent LLM draws per (parent,
      bottleneck, model) triple, to harvest sampling-level diversity.

    Workers per round = P × M × K × C.

    After workers return, candidates are deduplicated by PTX fingerprint
    (same normalized compiled PTX ⇒ same kernel) before being ranked and
    truncated to ``num_top_kernels``.
    """

    def __init__(
        self,
        num_top_kernels: int = 2,
        num_bottlenecks: int = 2,
        database: ProgramDatabase | None = None,
        logger: logging.Logger | None = None,
        models: list[str] | None = None,
        samples_per_prompt: int = 1,
        num_expanding_parents: int | None = None,
    ):
        """Initialize beam search strategy.

        Args:
            num_top_kernels: Number of top kernels to maintain in beam
            num_bottlenecks: Number of bottleneck directions to explore per kernel
            database: Optional program database for persistence
            logger: Optional logger
            models: Optional list of LLM model names. When provided, every
                (kernel, bottleneck) pair is expanded once per model.
            samples_per_prompt: Number of independent LLM samples to draw
                per (parent, bottleneck, model) triple.  Values >1 rely on
                the LLM being non-deterministic (temperature >0) to yield
                distinct candidates.  Default 1 preserves prior behavior.
            num_expanding_parents: How many of the top-N beam members to
                expand from each round.  ``None`` (default) expands from
                all beam members.  Use a small value (e.g. 1) to focus
                expansion on the leader while keeping a wider dedup buffer.
        """
        super().__init__(database, logger)
        BeamExpansion.__init__(
            self, num_top_kernels, num_bottlenecks, models, samples_per_prompt, num_expanding_parents,
        )
        self.top_kernels: list[ProgramEntry] = []

    @property
    def num_workers_needed(self) -> int:
        return self._dispatch().worker_count

    def initialize(self, initial_program: ProgramEntry) -> None:
        super().initialize(initial_program)
        self.top_kernels = [initial_program] * self.num_top_kernels
        dispatch = self._dispatch()
        models = ", ".join(map(str, self.models)) if self.models else "<default>"
        self.logger.info(
            "BeamSearch initialized: beam=%s parents=%s × %s bottlenecks × "
            "%s models [%s] × %s samples = %s workers",
            self.num_top_kernels, dispatch.parent_limit, dispatch.bottlenecks,
            len(dispatch.models), models, dispatch.samples, dispatch.worker_count,
        )

    def select_candidates(self, round_num: int) -> list[CandidateRequest]:
        """Return the worker requests for the current beam."""
        return self._dispatch().requests(self.top_kernels)

    def _record_round(
        self, results: Sequence[WorkerOutcome], round_num: int
    ) -> tuple[list[ProgramEntry], dict[str, str | None]]:
        previous_fingerprints = {
            entry.kernel_code: entry.ptx_hash for entry in self.top_kernels if entry.ptx_hash
        }
        entries = []
        models = {}
        for result in successful_workers(results):
            entry = self.record_verified(
                result, round_num,
                parent_id=result.get("parent_id"),
                ptx_hash=result.get("ptx_hash") or previous_fingerprints.get(result["kernel_code"]),
            )
            entries.append(entry)
            models[entry.program_id] = result.get("openai_model")
        return entries, models

    def update_with_results(self, results: Sequence[WorkerOutcome], round_num: int) -> None:
        """Retain the fastest representative of each compiled kernel."""
        new_entries, entry_models = self._record_round(results, round_num)
        pool = self.top_kernels + new_entries
        representatives = fastest_by_ptx(pool)
        self.top_kernels = sorted(
            representatives, key=program_runtime
        )[: self.num_top_kernels]

        self.save_round()

        if new_entries:
            best_new_entry = min(new_entries, key=program_runtime)
            best_new_model = entry_models.get(best_new_entry.program_id)
            model_tag = f" [{best_new_model}]" if best_new_model else ""
            self.logger.info(
                f"Round {round_num}: {len(new_entries)} successful, "
                f"PTX dedup {len(pool)}→{len(representatives)}, "
                f"best new: {format_runtime_ms(program_runtime(best_new_entry))}{model_tag}"
            )

    def _retained_programs(self) -> list[ProgramEntry]:
        return self.top_kernels
