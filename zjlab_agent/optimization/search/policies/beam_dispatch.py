# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""The worker budget and dispatch order for one beam expansion."""

from dataclasses import dataclass
from itertools import product
from math import prod
from zjlab_agent.optimization.round_contracts import CandidateRequest

from zjlab_agent.optimization.search.archive.models import ProgramEntry


@dataclass(eq=False, repr=False)
class BeamExpansion:
    """Keep worker budgeting and dispatch bound to the same expansion options."""

    num_top_kernels: int
    num_bottlenecks: int
    models: list[str] | None
    samples_per_prompt: int
    num_expanding_parents: int | None

    def __post_init__(self) -> None:
        self.samples_per_prompt = max(1, self.samples_per_prompt)
        self._expansion_models: list[str | None] = list(self.models) if self.models else [None]

    def _dispatch(self) -> "BeamDispatch":
        parent_limit = self.num_top_kernels
        if self.num_expanding_parents is not None:
            parent_limit = min(parent_limit, self.num_expanding_parents)
        return BeamDispatch(
            parent_limit, self.num_bottlenecks, self._expansion_models, self.samples_per_prompt,
        )


@dataclass(frozen=True)
class BeamDispatch:
    parent_limit: int
    bottlenecks: int
    models: list[str | None]
    samples: int

    @property
    def worker_count(self) -> int:
        """Capacity includes all configured parent slots."""
        return prod((self.parent_limit, self.bottlenecks, len(self.models), self.samples))

    def requests(self, beam: list[ProgramEntry]) -> list[CandidateRequest]:
        parents = enumerate(beam[:self.parent_limit])
        return [
            {
                "parent": parent,
                "bottleneck_id": bottleneck,
                "kernel_rank": rank,
                "openai_model": model,
                "sample_idx": sample,
            }
            for (rank, parent), bottleneck, model, sample in product(
                parents, range(1, self.bottlenecks + 1), self.models, range(self.samples),
            )
        ]
