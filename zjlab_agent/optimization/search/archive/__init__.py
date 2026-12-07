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

"""History module for tracking optimization programs.

Provides persistent storage for kernel programs discovered during optimization,
enabling resume, cross-pollination, and trajectory analysis.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from zjlab_agent.optimization.search.archive.store import ProgramDatabase
from zjlab_agent.optimization.search.archive.models import ProgramEntry, ProgramMetrics
from zjlab_agent.optimization.search.archive.json_db import JSONProgramDatabase

if TYPE_CHECKING:
    from zjlab_agent.optimization.search.archive.records import AttemptRecord, Outcome

_LEGACY_EXPORTS = ("AttemptRecord", "Outcome")

__all__ = [
    *_LEGACY_EXPORTS,
    "ProgramDatabase",
    "JSONProgramDatabase",
    "ProgramEntry",
    "ProgramMetrics",
]


def __getattr__(name: str):
    if name == "records":
        return import_module(".records", __name__)
    if name in _LEGACY_EXPORTS:
        attempts = import_module("zjlab_agent.optimization.components.searching.legacy_attempts")

        value = getattr(attempts, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"records"})
