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

"""Validate the CUDA optimization examples with their established input and tolerance rules."""

from __future__ import annotations

import inspect

import torch

if __package__:
    from .model_arguments import extract_model_arguments
else:
    from kernel_model_arguments import extract_model_arguments


_SCALAR_NAMES = {
    "dim", "negative_slope", "min_val", "max_val", "beta", "threshold",
    "alpha", "lambd", "upper", "lower", "p",
}
_MODEL_SETTINGS = {
    "weight", "w", "kernel_size", "stride", "padding", "dilation", "output_padding",
    "groups", "bias", "conv_bias", "eps", "num_groups", "normalized_shape",
} | _SCALAR_NAMES
_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
_TENSOR_NAMES = {"weight", "w", "bias", "conv_bias", "add_bias"}
_WEIGHT_HINTS = ("weight", "is_weight", "w.shape", "w.ndim", "kernel_size", "dilation")


def _model_arguments(model):
    parameters, weights = extract_model_arguments(model)
    for name in _SCALAR_NAMES:
        value = getattr(model, name, None)
        if hasattr(model, name) and not isinstance(value, (torch.Tensor, torch.nn.Module)):
            parameters.setdefault(name, value)
    return parameters, weights


def _requires_model(kernel, parameters):
    if _MODEL_SETTINGS.intersection(parameters):
        return True
    if any(param.kind in _VARIADIC for param in parameters.values()):
        try:
            source = inspect.getsource(kernel)
        except (OSError, TypeError):
            return False
        return any(hint in source for hint in _WEIGHT_HINTS)
    return False


def _uniform_scalar(value):
    if isinstance(value, (tuple, list)) and value and all(item == value[0] for item in value):
        return value[0]
    return value


def _call_candidate(kernel, model, inputs):
    parameters = inspect.signature(kernel).parameters
    if not _requires_model(kernel, parameters):
        return kernel(*inputs)

    values, weights = _model_arguments(model)
    variadic = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in parameters.values())
    if variadic and ("weight" in values or "w" in values):
        options = {name: _uniform_scalar(value) for name, value in values.items() if name not in _TENSOR_NAMES}
        return kernel(*inputs, *weights, **options)

    arguments = {}
    remaining = iter(inputs)
    for name, parameter in parameters.items():
        if parameter.kind in _VARIADIC:
            continue
        if name not in values:
            try:
                arguments[name] = next(remaining)
            except StopIteration:
                pass
            continue
        value = values[name]
        if isinstance(value, (tuple, list)) and (isinstance(parameter.default, int) or len(value) == 1):
            value = value[0]
        arguments[name] = value
    return kernel(**arguments)


def _prepare_input(value, device, dtype):
    if not isinstance(value, torch.Tensor):
        return value
    placed = value.to(device)
    return placed.to(dtype) if placed.is_floating_point() else placed


def verify_example(
    model_type, get_inputs, get_init_inputs, candidate, *, device="cuda", dtype=torch.bfloat16,
) -> bool:
    """Run the reference and candidate with the same example-provided inputs."""
    model = model_type(*get_init_inputs()).to(device).to(dtype)
    inputs = [_prepare_input(value, device, dtype) for value in get_inputs()]
    with torch.no_grad():
        reference = model(*inputs)
    actual = _call_candidate(candidate, model, inputs)
    if actual is None:
        actual = inputs[0]

    if reference.dim() == 0 and actual.dim() >= 1:
        actual = actual.mean()
    elif actual.dim() == 0 and reference.dim() >= 1:
        reference = reference.mean()

    if reference.dtype != actual.dtype:
        if actual.dtype == torch.float32 and reference.dtype in (torch.bfloat16, torch.float16):
            float_model = model_type(*get_init_inputs()).to(device).to(torch.float32)
            float_inputs = [value.to(torch.float32) if value.is_floating_point() else value for value in inputs]
            with torch.no_grad():
                reference = float_model(*float_inputs)
        else:
            actual = actual.to(reference.dtype)
    if torch.allclose(reference, actual, rtol=1e-2, atol=1e-2):
        print("PASS")
        return True
    print(f"FAIL: max difference = {(reference - actual).abs().max().item()}")
    return False
