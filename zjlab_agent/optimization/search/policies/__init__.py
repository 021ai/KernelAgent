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

"""Strategy module for controlling the optimization search loop."""

from dataclasses import fields
from logging import Logger
from typing import Any

from zjlab_agent.optimization.search.archive.store import ProgramDatabase
from zjlab_agent.optimization.search.policies.beam_dispatch import BeamExpansion
from zjlab_agent.optimization.search.policies.beam_search import BeamSearchStrategy
from zjlab_agent.optimization.search.policies.greedy import GreedyStrategy
from zjlab_agent.optimization.search.policies.strategy import SearchStrategy


_STRATEGIES = {
    "beam_search": (BeamSearchStrategy, tuple(option.name for option in fields(BeamExpansion))),
    "greedy": (GreedyStrategy, ("max_no_improvement",)),
}


def create_strategy(
    name: str, options: dict[str, Any], database: ProgramDatabase, logger: Logger
) -> SearchStrategy:
    try:
        strategy, keys = _STRATEGIES[name]
    except KeyError:
        raise ValueError(f"Unknown strategy: {name}. Use 'beam_search' or 'greedy'") from None
    selected = {key: options[key] for key in keys if key in options}
    return strategy(database=database, logger=logger, **selected)


__all__ = [
    "SearchStrategy",
    "BeamSearchStrategy",
    "GreedyStrategy",
    "create_strategy",
]
