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
"""Render the PyTorch reference embedded in a subgraph dispatch prompt."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _dimensions(shape: Any) -> list[str]:
    if shape is None:
        return []
    return [str(value) for value in (shape if isinstance(shape, list) else [shape])]


def format_shape(shape: Any) -> str:
    return f"[{', '.join(_dimensions(shape))}]"


def _format_tuple(shape: Any) -> str:
    dimensions = _dimensions(shape)
    trailing = "," if len(dimensions) == 1 else ""
    return f"({', '.join(dimensions)}{trailing})"


def _weight_metadata(subgraph: Mapping[str, Any]) -> Mapping[str, Any]:
    for field in ("weights_fused", "weights_original", "weights"):
        weights = subgraph.get(field)
        if weights:
            return weights if isinstance(weights, dict) else {}
    return {}


def _spatial_arguments(
    op: Mapping[str, Any], defaults: Mapping[str, tuple[int, int]],
) -> list[str]:
    return [
        f"{field}={_format_tuple(op.get(field, default))}"
        for field, default in defaults.items()
    ]


def _convolution(
    tensor: str, kind: str, op: Mapping[str, Any], weights: Mapping[str, Any],
) -> tuple[str, list[str]]:
    transposed = kind == "conv_transpose2d"
    metadata_name = "conv_transpose.weight" if transposed else "conv_weight"
    weight = (
        "weight"
        if metadata_name not in weights and "weight" in weights
        else metadata_name.replace(".", "_")
    )
    params = [weight]
    if "bias" in weights:
        params.append("bias")

    defaults = {"stride": (1, 1), "padding": (0, 0), "dilation": (1, 1)}
    if transposed:
        defaults["output_padding"] = (0, 0)
    arguments = [tensor, *params, *_spatial_arguments(op, defaults)]
    arguments.append(f"groups={op.get('groups', 1)}")
    return f"{tensor} = F.{kind}({', '.join(arguments)})", params


def _pool(tensor: str, kind: str, op: Mapping[str, Any]) -> str:
    defaults = {"kernel_size": (2, 2), "stride": (2, 2), "padding": (0, 0)}
    arguments = [tensor, *_spatial_arguments(op, defaults)]
    if kind == "max_pool2d":
        dilation = _format_tuple(op.get("dilation", (1, 1)))
        ceil_mode = str(bool(op.get("ceil_mode", False))).lower()
        arguments.extend([f"dilation={dilation}", f"ceil_mode={ceil_mode}"])
    return f"{tensor} = F.{kind}({', '.join(arguments)})"


def build_reference(subgraph: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Return the reference source and its ordered weight and bias names."""
    inputs = subgraph.get("inputs")
    names = (
        [f"x{index}" for index in range(len(inputs))]
        if isinstance(inputs, list) and inputs
        else ["x"]
    )
    tensor = names[0]
    body: list[str] = []
    params: list[str] = []

    for op in subgraph.get("ops") or ():
        if not isinstance(op, dict):
            continue
        kind = str(op.get("op"))
        if kind in {"conv2d", "conv_transpose2d"}:
            line, op_params = _convolution(tensor, kind, op, _weight_metadata(subgraph))
            params.extend(op_params)
        elif kind in {"max_pool2d", "avg_pool2d"}:
            line = _pool(tensor, kind, op)
        elif kind in {"relu", "tanh", "sigmoid"}:
            line = f"{tensor} = torch.{kind}({tensor})"
        elif kind == "batch_norm":
            params.extend(["bn_weight", "bn_bias", "bn_running_mean", "bn_running_var"])
            momentum, eps = op.get("momentum", 0.1), op.get("eps", 1e-5)
            line = (
                f"{tensor} = F.batch_norm({tensor}, bn_running_mean, bn_running_var, "
                f"bn_weight, bn_bias, training=False, momentum={momentum}, eps={eps})"
            )
        elif kind == "group_norm":
            params.extend(["gn_weight", "gn_bias"])
            groups, eps = int(op.get("num_groups", 1)), op.get("eps", 1e-5)
            line = f"{tensor} = F.group_norm({tensor}, {groups}, gn_weight, gn_bias, eps={eps})"
        elif kind in {"add", "sum"}:
            other = names[1] if len(names) > 1 else tensor
            line = f"{tensor} = {tensor} + {other}"
        elif kind == "gemm":
            params.extend(["linear_weight", "linear_bias"])
            line = f"{tensor} = torch.nn.functional.linear({tensor}, linear_weight, linear_bias)"
        else:
            line = f"# TODO: op '{kind}' not explicitly handled; update generator if needed"
        body.append(line)

    lines = [
        "import torch",
        "import torch.nn.functional as F",
        "",
        f"def reference({', '.join(names)}):",
        "",
        *(f"    {line}" for line in body or ["return x"]),
        f"    return {tensor}",
    ]
    return "\n".join(lines) + "\n", params
