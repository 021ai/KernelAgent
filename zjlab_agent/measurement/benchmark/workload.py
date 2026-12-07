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

"""Load benchmark workloads and prepare a reference model and inputs.

Based on benchmark utilities inspired by KernelBench timing.py.
"""

import hashlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import torch


class CompilationError(RuntimeError):
    """Raised when Python source cannot provide a benchmark workload."""


def import_module(path: Path, module_name: str | None = None) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    name = module_name if module_name is not None else f"mod_{hashlib.md5(str(path).encode()).hexdigest()}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CompilationError(f"Failed to create spec for {path}")

    module = importlib.util.module_from_spec(spec)
    existing = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException as error:
        if existing is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = existing
        if not isinstance(error, Exception):
            raise
        raise CompilationError(f"Failed to import {path}: {error}") from error
    return module


def _required_export(module: ModuleType, name: str, error: str) -> Any:
    value = getattr(module, name, None)
    if value is None:
        raise CompilationError(error)
    return value


def load_problem_interface(problem_file: Path) -> tuple[type, Callable, Callable | None]:
    module = import_module(problem_file, "problem")
    return (
        _required_export(module, "Model", "Problem file must define 'Model' class"),
        _required_export(module, "get_inputs", "Problem file must define 'get_inputs()' function"),
        getattr(module, "get_init_inputs", None),
    )


def _as_items(values: Any) -> tuple:
    return tuple(values) if isinstance(values, (tuple, list)) else (values,)


def _move_inputs(inputs: tuple, device: torch.device | str, dtype_for_input) -> tuple:
    result = []
    for index, value in enumerate(inputs):
        if isinstance(value, torch.Tensor):
            value = value.to(device=device)
            if value.is_floating_point():
                target_dtype = dtype_for_input(index)
                if target_dtype is not None:
                    value = value.to(dtype=target_dtype)
        result.append(value)
    return tuple(result)


def prepare_inputs(
    get_inputs: Callable,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    return _move_inputs(_as_items(get_inputs()), device, lambda _: dtype)


def prepare_pytorch_model(
    problem_file: Path,
    device: torch.device | str = "cuda",
    dtype: torch.dtype | None = None,
) -> tuple[torch.nn.Module, tuple]:
    model_type, get_inputs, get_init_inputs = load_problem_interface(problem_file)
    init = _as_items(get_init_inputs()) if get_init_inputs is not None else ()
    model = model_type(*init).to(device=device)
    has_parameters = any(parameter.numel() > 0 for parameter in model.parameters())
    inputs = _as_items(get_inputs())
    target_dtype = dtype or torch.bfloat16
    if has_parameters:
        model = model.to(target_dtype)

    preserve_loss_dtypes = not has_parameters and isinstance(model, torch.nn.modules.loss._Loss)
    def input_dtype(index: int) -> torch.dtype | None:
        if preserve_loss_dtypes:
            return torch.float32 if index == 0 else None
        return target_dtype

    return model, _move_inputs(inputs, device, input_dtype)


def load_kernel_function(kernel_file: Path) -> Callable:
    module = import_module(kernel_file, "kernel")
    return _required_export(
        module, "kernel_function", f"Kernel file {kernel_file.name} must define 'kernel_function'",
    )
