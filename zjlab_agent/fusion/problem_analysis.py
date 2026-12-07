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
"""Deterministic features used by the fusion routing policy."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass


_HARD_OP_TOKENS = {
    # canonical names
    "conv_transpose2d",
    "multiheadattention",
    "scaled_dot_product_attention",
    "attention",
    # functions that often imply attention-like patterns
    "softmax",
    "einsum",
    # normalization that in practice splits/fuses separately
    "group_norm",
}

_CONV_OP_TOKENS = {"conv2d", "conv1d", "conv3d"}
_POOL_OP_TOKENS = {
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
}
_ACT_TOKENS = {"relu", "gelu", "tanh", "sigmoid", "silu", "mish", "leaky_relu"}


@dataclass
class Complexity:
    has_control_flow: bool
    has_attention_like: bool
    has_conv_transpose: bool
    has_group_norm: bool
    has_conv: bool
    pool_ops: int
    act_ops: int
    chain_len_estimate: int
    raw_op_names: dict[str, int]

    def route_to_fuser(self) -> bool:
        has_structure = self.has_control_flow or self.has_conv_transpose
        if self.has_attention_like:
            return has_structure or self.has_group_norm or self.chain_len_estimate > 3
        return (
            has_structure
            or (self.has_group_norm and (self.has_conv or self.pool_ops > 0))
            or self.chain_len_estimate >= 4
        )


def _qualified_name(node: ast.AST) -> str:
    segments = []
    while isinstance(node, ast.Attribute):
        segments.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        segments.append(node.id)
    return ".".join(reversed(segments)).lower()


def _scan_source_text(code: str) -> Complexity:
    text = code.lower()
    chain_tokens = _CONV_OP_TOKENS | _POOL_OP_TOKENS | _ACT_TOKENS | {"matmul", "bmm", "einsum"}
    return Complexity(
        has_control_flow=any(token in text for token in (" if ", " for ", " while ")),
        has_attention_like=any(token in text for token in _HARD_OP_TOKENS),
        has_conv_transpose="conv_transpose2d" in text,
        has_group_norm="groupnorm" in text or "group_norm" in text,
        has_conv=any(token in text for token in _CONV_OP_TOKENS),
        pool_ops=sum(text.count(token) for token in _POOL_OP_TOKENS),
        act_ops=sum(text.count(token) for token in _ACT_TOKENS),
        chain_len_estimate=sum(
            line.strip().startswith("x =") and any(token in line for token in chain_tokens)
            for line in text.splitlines()
        ),
        raw_op_names={},
    )


def analyze_problem_code(code: str) -> Complexity:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _scan_source_text(code)

    names: Counter[str] = Counter()
    base_names: Counter[str] = Counter()
    chain_length = 0
    has_control_flow = False
    pending = [tree]
    while pending:
        node = pending.pop()
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
        if isinstance(node, ast.Call):
            name = _qualified_name(node.func)
            if name:
                names[name] += 1
                base_names[name.rsplit(".", 1)[-1]] += 1
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            chain_length += any(isinstance(target, ast.Name) and target.id == "x"
                                for target in node.targets)
        elif isinstance(node, ast.FunctionDef) and node.name == "forward" and not has_control_flow:
            has_control_flow = any(
                isinstance(child, (ast.If, ast.For, ast.While)) for child in ast.walk(node)
            )

    return Complexity(
        has_control_flow=has_control_flow,
        has_attention_like=not _HARD_OP_TOKENS.isdisjoint(base_names),
        has_conv_transpose="conv_transpose2d" in base_names,
        has_group_norm="group_norm" in base_names,
        has_conv=not _CONV_OP_TOKENS.isdisjoint(base_names),
        pool_ops=sum(base_names[name] for name in _POOL_OP_TOKENS),
        act_ops=sum(base_names[name] for name in _ACT_TOKENS),
        chain_len_estimate=chain_length,
        raw_op_names=dict(names),
    )
