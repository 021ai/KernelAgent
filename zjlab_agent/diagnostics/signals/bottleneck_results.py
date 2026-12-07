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

"""Normalize bottleneck analysis results from a model reply."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields
from typing import Any

from zjlab_agent.llm_output.json_values import json_containers


BOTTLENECK_CATEGORIES = {"memory", "compute", "underutilized"}


@dataclass
class BottleneckResult:
    category: str
    summary: str
    reasoning: str
    root_causes: list[dict[str, Any]] = field(default_factory=list)
    recommended_fixes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {column.name: getattr(self, column.name) for column in fields(self)}



@dataclass(frozen=True)
class BottleneckFocus:
    category: str
    summary: str
    reasoning: str
    root_cause: dict[str, Any]
    recommended_fix: dict[str, Any]

    @classmethod
    def from_result(cls, result: BottleneckResult):
        return cls(
            result.category, result.summary, result.reasoning,
            result.root_causes[0] if result.root_causes else {},
            result.recommended_fixes[0] if result.recommended_fixes else {},
        )

    def prompt_fields(self) -> dict[str, Any]:
        return vars(self).copy()


def _objects(values: object) -> Iterator[dict[str, Any]]:
    if isinstance(values, list):
        yield from (value for value in values if isinstance(value, dict))


def _fixes(values: object) -> Iterator[dict[str, Any]]:
    for fix in _objects(values):
        yield {"fix": fix.get("fix", ""), "rationale": fix.get("rationale", "")}


def _parse_bottleneck_list(
    items: Iterable[dict[str, Any]], fallback_category: str,
) -> list[BottleneckResult]:
    results = []
    for item in items:
        category = item.get("category", fallback_category)
        if not isinstance(category, str) or category not in BOTTLENECK_CATEGORIES:
            category = fallback_category

        causes, suggestions = [], []
        for entry in _objects(item.get("root_causes")):
            fixes = list(_fixes(entry.get("fixes")))
            causes.append({
                "cause": entry.get("cause", "Unknown"),
                "evidence": entry.get("evidence", []),
                "fixes": fixes,
            })
            suggestions.extend(fixes)
        for fix in _fixes(item.get("recommended_fixes")):
            if fix not in suggestions:
                suggestions.append(fix)
        results.append(BottleneckResult(
            category, item.get("summary", f"{category}-bound"),
            item.get("reasoning", ""), causes, suggestions,
        ))
    return results


def parse_bottleneck_response(
    response: str, fallback_category: str = "underutilized",
) -> list[BottleneckResult]:
    """Use the first usable top-level array or object in the response."""
    for value in json_containers(response):
        if isinstance(value, dict):
            return _parse_bottleneck_list((value,), fallback_category)
        if not value:
            return []
        rows = list(_objects(value))
        if rows:
            return _parse_bottleneck_list(rows, fallback_category)
    return []
