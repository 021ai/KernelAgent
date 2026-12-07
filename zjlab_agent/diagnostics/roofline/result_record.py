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

"""Shared export and profile-cache fields for roofline measurements."""

from collections.abc import Iterable
from dataclasses import is_dataclass
from typing import Any, TypeVar

from zjlab_agent.artifacts.files import DataclassSnapshot


_Result = TypeVar("_Result", bound="RooflineRecord")


class RooflineRecord(DataclassSnapshot):
    """Serialize either a measured result or the platform default."""

    @classmethod
    def unmeasured(
        cls: type[_Result], *, warnings: Iterable[str] = (), zero: int | float = 0.0,
    ) -> _Result:
        """Create an independent result for missing or disabled measurements."""
        return cls(
            efficiency_pct=zero,
            compute_sol_pct=zero,
            memory_sol_pct=zero,
            bottleneck="unknown",
            at_roofline=False,
            headroom_pct=100 + zero,
            uses_tensor_cores=False,
            warnings=list(warnings),
        )


def stop_decision(reason: str = "") -> tuple[bool, str]:
    """A nonempty reason records why profiling stopped the optimization."""
    return bool(reason), reason


_CACHE_FIELDS = ("efficiency_pct", "compute_sol_pct", "memory_sol_pct", "bottleneck")


def cached_roofline_fields(result: RooflineRecord) -> dict[str, Any]:
    """Select the roofline values passed from the manager to workers."""
    if isinstance(result, RooflineRecord) and is_dataclass(result):
        return DataclassSnapshot.to_dict(result, only=_CACHE_FIELDS)
    return {name: getattr(result, name) for name in _CACHE_FIELDS}
