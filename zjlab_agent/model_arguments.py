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

"""Collect model parameters and layer settings for kernel calls."""

from typing import Any

import torch


_CONV_TYPES = (
    torch.nn.Conv1d,
    torch.nn.Conv2d,
    torch.nn.Conv3d,
    torch.nn.ConvTranspose1d,
    torch.nn.ConvTranspose2d,
    torch.nn.ConvTranspose3d,
)
_NORM_TYPES = (
    torch.nn.BatchNorm1d,
    torch.nn.BatchNorm2d,
    torch.nn.BatchNorm3d,
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.InstanceNorm1d,
    torch.nn.InstanceNorm2d,
    torch.nn.InstanceNorm3d,
)
_POOL_TYPES = (
    torch.nn.MaxPool1d,
    torch.nn.MaxPool2d,
    torch.nn.MaxPool3d,
    torch.nn.AvgPool1d,
    torch.nn.AvgPool2d,
    torch.nn.AvgPool3d,
    torch.nn.AdaptiveAvgPool1d,
    torch.nn.AdaptiveAvgPool2d,
    torch.nn.AdaptiveAvgPool3d,
    torch.nn.AdaptiveMaxPool1d,
    torch.nn.AdaptiveMaxPool2d,
    torch.nn.AdaptiveMaxPool3d,
)


_POOL_FIELDS = ("kernel_size", "stride", "padding", "dilation")
_CONV_FIELDS = ("stride", "padding", "dilation", "output_padding")
_NORM_FIELDS = ("eps", "num_groups", "normalized_shape")


def _add_defaults(values: dict[str, Any], module: torch.nn.Module, fields: tuple[str, ...]) -> None:
    for field in fields:
        value = getattr(module, field, None)
        if value is not None:
            values.setdefault(field, value)


def _add_weight_aliases(values: dict[str, Any], weight: torch.Tensor) -> None:
    values.setdefault("weight", weight)
    values.setdefault("w", weight)


def extract_model_arguments(model: torch.nn.Module) -> tuple[dict[str, Any], list[torch.Tensor]]:
    parameters: dict[str, Any] = {}
    weights: list[torch.Tensor] = []
    for _, module in model.named_modules():
        if isinstance(module, (*_CONV_TYPES, torch.nn.Linear)):
            weight = getattr(module, "weight", None)
            if weight is None:
                continue
            weights.append(weight)
            _add_weight_aliases(parameters, weight)
            bias = getattr(module, "bias", None)
            if bias is not None:
                parameters.setdefault("conv_bias", bias)
                parameters.setdefault("bias", bias)
            _add_defaults(parameters, module, _CONV_FIELDS)
            if hasattr(module, "groups"):
                parameters.setdefault("groups", module.groups)
        elif isinstance(module, _NORM_TYPES):
            weight = getattr(module, "weight", None)
            if weight is not None:
                _add_weight_aliases(parameters, weight)
            _add_defaults(parameters, module, ("bias",))
            for field in _NORM_FIELDS:
                if hasattr(module, field):
                    parameters[field] = getattr(module, field)
        elif isinstance(module, _POOL_TYPES):
            _add_defaults(parameters, module, _POOL_FIELDS)

    root_bias = getattr(model, "bias", None)
    if isinstance(root_bias, torch.Tensor):
        parameters["add_bias"] = root_bias
        parameters.setdefault("bias", root_bias)
    return parameters, weights
