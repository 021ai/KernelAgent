#!/usr/bin/env python3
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
"""Parse and aggregate ordered subgraph descriptions."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


_JSON_BLOCK_RE = re.compile(
    r"^```[ \t]*(json)?[ \t]*\n([\s\S]*?)^```[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)


def _extract_json_block(text: str) -> str:
    tagged = plain = None
    for match in _JSON_BLOCK_RE.finditer(text):
        if match.group(1):
            tagged = match.group(2)
        else:
            plain = match.group(2)
    if tagged is not None:
        return tagged
    if plain is not None:
        return plain
    start, stop = text.find("["), text.rfind("]")
    return text[start : stop + 1] if 0 <= start < stop else ""


class InvalidSubgraphArtifact(ValueError):
    """The saved subgraph description must have a top-level array."""


def read_subgraph_artifact(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        subgraphs = json.load(source)
    if not isinstance(subgraphs, list):
        raise InvalidSubgraphArtifact("subgraphs.json must be a JSON array")
    return subgraphs


def parse_subgraphs(text: str) -> list[dict[str, Any]]:
    data = json.loads(_extract_json_block(text))
    if not isinstance(data, list):
        raise ValueError("LLM output JSON is not a list")
    if any(not isinstance(item, dict) for item in data):
        raise ValueError("LLM output JSON contains a non-object subgraph")
    return data


def _specification(item: dict[str, Any]) -> str:
    inputs = item.get("inputs")
    signature = {
        "ops": item.get("ops") or [],
        "in": item.get("input_shape") if inputs is None else inputs,
        "out": item.get("output_shape"),
        "layout": item.get("data_layout"),
        "dtype": item.get("dtype"),
    }
    for field, key in (("weights", "w"), ("weights_fused", "wf"), ("weights_original", "wo")):
        value = item.get(field)
        signature[key] = value if isinstance(value, dict) else {}
    return json.dumps(signature, sort_keys=True)


def _count(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 1


def merge_subgraphs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_signature: dict[str, dict[str, Any]] = {}
    for item in items:
        signature = _specification(item)
        previous = by_signature.get(signature)
        if previous is not None:
            previous["count"] += _count(item.get("count") or 1)
            continue
        entry = dict(item)
        if not entry.get("id"):
            identifier = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]
            entry["id"] = f"sg_{identifier}"
        entry["count"] = _count(entry.get("count"))
        by_signature[signature] = entry
    return list(by_signature.values())
