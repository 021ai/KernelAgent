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
"""Render generated modules and subgraphs for the fusion console."""

import ast
from pathlib import Path

from zjlab_agent.fusion.subgraph_specs import InvalidSubgraphArtifact, read_subgraph_artifact


def _base_name(expression: ast.expr) -> str:
    if isinstance(expression, ast.Name):
        return expression.id
    if not isinstance(expression, ast.Attribute):
        return ast.dump(expression, include_attributes=False)
    parts = []
    while isinstance(expression, ast.Attribute):
        parts.append(expression.attr)
        expression = expression.value
    if isinstance(expression, ast.Name):
        parts.append(expression.id)
    return ".".join(reversed(parts))


def _declaration(node: ast.ClassDef | ast.FunctionDef) -> str:
    doc = ast.get_docstring(node) or ""
    first_line = next(iter(doc.strip().splitlines()), "")
    return f"- **`{node.name}`** — {first_line or 'No docstring provided.'}"


def format_module_summary(code: str) -> str:
    if not code.strip():
        return "*No code generated.*"
    try:
        statements = ast.parse(code).body
    except SyntaxError as exc:
        return f"*Unable to parse generated code: {exc}*"

    classes = [node for node in statements if isinstance(node, ast.ClassDef)]
    functions = [node for node in statements if isinstance(node, ast.FunctionDef)]
    lines = ["## 🧩 Fusion Module Summary"]
    if not classes:
        lines.append("- *(No classes found in generated code.)*")
    for node in classes:
        bases = ", ".join(map(_base_name, node.bases)) or "(no explicit bases)"
        lines.extend((_declaration(node), f"  - Bases: {bases}"))
        methods = ", ".join(method.name for method in node.body if isinstance(method, ast.FunctionDef))
        if methods:
            lines.append(f"  - Methods: {methods}")
    if functions:
        lines.append("\n### Top-level Functions")
        lines.extend(map(_declaration, functions))
    return "\n".join(lines)


_OPERATION_FIELDS = (
    "in_channels", "out_channels", "num_groups", "num_channels", "kernel_size",
    "stride", "padding", "dilation", "output_padding", "groups", "affine", "approximate", "eps",
)


def _format_operation(operation: object) -> str:
    if not isinstance(operation, dict):
        return str(operation)
    params = ", ".join(
        f"{field}={operation[field]}" for field in _OPERATION_FIELDS if operation.get(field) is not None
    )
    return f"{operation.get('op', 'op')}({params})"


def format_subgraphs(items: list[dict]) -> str:
    if not items:
        return "*No subgraphs.*"
    lines = []
    for index, item in enumerate(items, start=1):
        title = item.get("type") or "subgraph"
        identity = item.get("id") or f"sg_{index}"
        lines.extend((f"- Subgraph {index}: {title}", f"  - id: {identity}"))
        ops = item.get("ops") or []
        if isinstance(ops, list):
            lines.append("  - ops: " + ", ".join(map(_format_operation, ops)))
        inputs, output = item.get("input_shape") or item.get("inputs"), item.get("output_shape")
        if inputs is not None and output is not None:
            multiple = isinstance(inputs, list) and inputs and isinstance(inputs[0], list)
            lines.append(f"  - inputs: {inputs}" if multiple else f"  - input: {inputs}, output: {output}")
        weights = item.get("weights_fused") or item.get("weights")
        if weights:
            summary = ", ".join(f"{key} {value}" for key, value in weights.items()) if isinstance(weights, dict) else ""
            lines.append(f"  - weights_fused: {summary}")
    return "\n".join(lines)


def format_subgraph_artifact(path: Path) -> str:
    try:
        subgraphs = read_subgraph_artifact(path)
    except InvalidSubgraphArtifact:
        return "*Invalid subgraph JSON produced.*"
    return format_subgraphs(subgraphs)


def format_run_info(run_dir: Path, reason: str, elapsed: float, winner: str | None) -> str:
    lines = [
        "## 📁 Run Information", f"- Run directory: `{run_dir}`",
        f"- Winner: `{winner or 'None'}`", f"- Reason: {reason}", f"- Runtime: {elapsed:.2f} s",
    ]
    stream_log = run_dir / "orchestrator" / "stream.log"
    if stream_log.exists():
        lines.append(f"- Stream log: `{stream_log}`")
    return "\n".join(lines)
