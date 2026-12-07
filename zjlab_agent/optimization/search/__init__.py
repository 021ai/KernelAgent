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

"""Searching infrastructure for kernel optimization.

Provides program database, search strategies, and mutation strategies.
"""

from importlib import import_module

from zjlab_agent._package_exports import lazy_exports as _lazy_exports


__all__, _export, __dir__ = _lazy_exports(globals(), {
    "ProgramDatabase": ".archive",
    "JSONProgramDatabase": ".archive",
    "ProgramEntry": ".archive",
    "ProgramMetrics": ".archive",
    "SearchStrategy": ".policies",
    "BeamSearchStrategy": ".policies",
    "GreedyStrategy": ".policies",
})


_LEGACY_CHILDREN = frozenset({"history", "strategy", "sampling", "mutation", "legacy_attempts"})


def __getattr__(name: str):
    if name in _LEGACY_CHILDREN:
        return import_module(f"zjlab_agent.optimization.components.searching.{name}")
    return _export(name)
