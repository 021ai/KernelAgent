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

"""Bind benchmark inputs and model parameters to generated kernel signatures."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from zjlab_agent.model_arguments import extract_model_arguments as extract_model_arguments

from zjlab_agent.measurement.benchmark.workload import load_kernel_function


_MODEL_ARGUMENTS = {"weight", "w", "kernel_size", "stride", "padding", "dilation"}
_SOURCE_HINTS = ("weight", "is_weight", "w.shape", "w.ndim", "kernel_size", "dilation")
_TENSOR_ARGUMENTS = {"weight", "w", "bias", "conv_bias", "add_bias"}


def _signature_hints(kernel: Callable) -> tuple[list[str], bool, bool]:
    try:
        parameters = inspect.signature(kernel).parameters
    except Exception:
        return [], False, False
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    names = [name for name, parameter in parameters.items() if parameter.kind not in variadic]
    kinds = {parameter.kind for parameter in parameters.values()}
    source_required = bool(kinds.intersection(variadic)) and not _MODEL_ARGUMENTS.intersection(names)
    needs_model = bool(_MODEL_ARGUMENTS.intersection(names))
    if source_required:
        try:
            source = inspect.getsource(kernel)
        except Exception:
            source = ""
        needs_model = any(hint in source for hint in _SOURCE_HINTS)
    return names, inspect.Parameter.VAR_POSITIONAL in kinds, needs_model


def _scalar_if_uniform(value: Any) -> Any:
    if isinstance(value, (tuple, list)) and value and all(member == value[0] for member in value):
        return value[0]
    return value


def _bind_arguments(
    kernel: Callable, names: list[str], variadic: bool, parameters: dict[str, Any],
    weights: list[torch.Tensor],
) -> Callable:
    if variadic and weights:
        def invoke_with_weights(*inputs, **kwargs):
            config = {
                key: _scalar_if_uniform(value)
                for key, value in parameters.items() if key not in _TENSOR_ARGUMENTS
            }
            return kernel(*inputs, *weights, **config)
        return invoke_with_weights

    def invoke_by_name(*inputs, **kwargs):
        remaining = iter(inputs)
        bound = {}
        for name in names:
            if name in parameters:
                bound[name] = _scalar_if_uniform(parameters[name])
            else:
                try:
                    bound[name] = next(remaining)
                except StopIteration:
                    continue
        return kernel(**bound)
    return invoke_by_name


def prepare_kernel_call(
    kernel_file: Path,
    model_type: type,
    reference: torch.nn.Module | None,
    init_inputs: list,
    device: torch.device,
    dtype: torch.dtype,
    quiet: bool = False,
) -> tuple[Callable, list]:
    kernel = load_kernel_function(kernel_file)
    names, variadic, needs_model = _signature_hints(kernel)
    if not needs_model:
        return kernel, init_inputs if init_inputs else []
    if model_type is None:
        return kernel, []

    try:
        model = reference if reference is not None else model_type(*init_inputs).to(device=device, dtype=dtype)
        parameters, weights = extract_model_arguments(model)
        if parameters:
            kernel = _bind_arguments(kernel, names, variadic, parameters, weights)
    except Exception as exc:
        if not quiet:
            print(f"⚠️  Warning: Failed to extract model parameters: {exc}")
            print("   Falling back to direct kernel invocation")
    return kernel, []
