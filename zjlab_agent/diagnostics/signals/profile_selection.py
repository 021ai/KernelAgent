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

"""Select representative measurements from flat or per-kernel profiles."""

from collections.abc import Mapping
from typing import Any


def primary_metrics(
    profile: dict[str, Any], *, prefer_generated: bool = True,
) -> dict[str, Any]:
    first = None
    for name, metrics in profile.items():
        if not isinstance(metrics, Mapping):
            continue
        if not prefer_generated or not name.startswith(("at::", "void at::")):
            return dict(metrics)
        if first is None:
            first = metrics
    return profile if first is None else dict(first)
