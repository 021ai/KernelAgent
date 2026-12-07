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
"""Inspect common subgraph shapes and optional torch.compile diagnostics."""

from __future__ import annotations

import importlib.util
from itertools import islice
from pathlib import Path

from zjlab_agent.targets.devices import get_platform
from .fusion_presenter import format_subgraphs


_CONVOLUTION_DIMENSIONS = ("kernel_size", "stride", "padding", "dilation")
_DISPLAY_KERNELS = (
    "triton", "cudnn", "onednn", "conv", "group_norm",
    "batch_norm", "gelu", "tanh", "sycl",
)


def _shape(tensor):
    return list(map(int, tensor.shape))


def _weights(layer):
    return {
        key: _shape(value) if value is not None else None
        for key, value in (("weight", layer.weight), ("bias", layer.bias))
    }


def _convolution(layer, tensor, activation: str, *, transposed: bool) -> dict:
    kind = "conv_transpose2d" if transposed else "conv2d"
    dtype = str(tensor.dtype).split(".")[-1]
    dims = (*_CONVOLUTION_DIMENSIONS, "output_padding") if transposed else _CONVOLUTION_DIMENSIONS
    operation = {
        "op": kind,
        "in_channels": int(layer.in_channels),
        "out_channels": int(layer.out_channels),
        **{key: list(map(int, getattr(layer, key))) for key in dims},
        "groups": int(layer.groups),
        "bias": layer.bias is not None,
    }
    identifier = f"conv2d_{activation}"
    if transposed:
        batch, channels, height, width = _shape(tensor)[:4]
        identifier = f"convtranspose2d_{activation}_N{batch}_C{channels}_{height}x{width}_to_N{batch}_C{layer.out_channels}"
    return {
        "id": identifier, "type": f"{kind}+{activation}", "data_layout": "NCHW",
        "dtype": dtype, "ops": [operation, {"op": activation}],
        "input_shape": _shape(tensor), "output_shape": None,
        "weights_fused": _weights(layer),
    }


def _group_norm(layer, tensor) -> dict:
    return {
        "id": f"group_norm_N{tensor.shape[0]}_C{int(layer.num_channels)}",
        "type": "group_norm", "data_layout": "NCHW",
        "dtype": str(tensor.dtype).split(".")[-1],
        "ops": [{
            "op": "group_norm", "num_groups": int(layer.num_groups),
            "num_channels": int(layer.num_channels), "eps": float(layer.eps),
            "affine": bool(layer.affine),
        }],
        "input_shape": None, "output_shape": None, "weights_fused": _weights(layer),
    }


def _profile_note(torch, model, tensor, *, xpu: bool) -> str:
    from torch.profiler import profile, ProfilerActivity

    compiled = torch.compile(model, backend="inductor")
    runtime = getattr(torch, "xpu", None) if xpu else torch.cuda
    activities = [ProfilerActivity.CPU]
    activity = getattr(ProfilerActivity, "XPU", None) if xpu else ProfilerActivity.CUDA
    if runtime is not None and activity is not None and (xpu or runtime.is_available()):
        activities.append(activity)
    with profile(activities=activities, record_shapes=False) as profiler, torch.no_grad():
        compiled(tensor)
        if runtime is not None and (xpu or runtime.is_available()):
            runtime.synchronize()

    events = profiler.key_averages()
    if xpu:
        tags = ("triton", "xpu", "onednn", "sycl")
        kernels = [event for event in events if any(tag in (event.key or "").lower() for tag in tags)]
    else:
        cuda = torch.device("cuda").type
        kernels = [event for event in events if getattr(event, "device_type", None) == cuda]
        if not kernels:
            kernels = [event for event in events if any(tag in (event.key or "").lower() for tag in ("triton", "cuda"))]

    names = (
        f"{event.key} x{int(event.count)}" for event in kernels
        if any(token in (event.key or "").lower() for token in _DISPLAY_KERNELS)
    )
    label = "xpu_kernels" if xpu else "cuda_kernels"
    return f"{label}={len(kernels)}; sample: " + (", ".join(islice(names, 8)) or "(none)")


def _compile_notes(torch, model, tensor, *, xpu: bool) -> list[str]:
    import torch._dynamo as dynamo

    notes = []
    try:
        report = dynamo.explain(model)(tensor)
        count = getattr(report, "graph_count", None)
        count = len(report.graphs) if count is None else int(count)
        notes.append(f"graphs={count}, graph_breaks={int(getattr(report, 'graph_break_count', 0))}")
    except Exception as error:
        notes.append(f"explain failed: {error}")
    try:
        notes.append(_profile_note(torch, model, tensor, xpu=xpu))
    except Exception as error:
        notes.append(f"profiler failed: {error}")
    return notes


def render_compile_preview(problem: Path, *, strict: bool, target_platform: str) -> str:
    try:
        import torch

        spec = importlib.util.spec_from_file_location("kb_dyn", str(problem))
        if spec is None or spec.loader is None:
            return "*Unable to import problem file.*"
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        platform = get_platform(target_platform)
        xpu = platform.name == "xpu"
        if xpu:
            if not hasattr(torch, "xpu") or not torch.xpu.is_available():
                return "*Intel XPU not available. Install PyTorch with XPU support.*"
        elif not torch.cuda.is_available():
            return "*CUDA not available.*"

        model = module.Model(*module.get_init_inputs()).eval().to(platform.device_string)
        tensor = module.get_inputs()[0].to(platform.device_string)
        names = module.Model.forward.__code__.co_names
        activation = next((name for name in ("gelu", "tanh") if name in names), "activation")
        transposed = hasattr(model, "conv_transpose")
        conv = model.conv_transpose if transposed else getattr(model, "conv", None)
        norm = getattr(model, "group_norm", None)
        if norm is None:
            norm = getattr(model, "gn", None)

        groups = []
        if conv is not None:
            groups.append(_convolution(conv, tensor, activation, transposed=transposed))
        if norm is not None:
            groups.append(_group_norm(norm, tensor))
        notes = _compile_notes(torch, model, tensor, xpu=xpu) if strict else []
        if conv is not None:
            try:
                with torch.no_grad():
                    activate = getattr(torch.nn.functional, activation, torch.tanh)
                    output = activate(conv(tensor))
                    groups[0]["output_shape"] = _shape(output)
                    if norm is not None:
                        groups[1]["input_shape"] = _shape(output)
                        groups[1]["output_shape"] = _shape(norm(output))
            except Exception as error:
                notes.append(f"shape-probe failed: {error}")

        preview = format_subgraphs(groups)
        return preview + "\n\n> " + "\n> ".join(notes) if notes else preview
    except Exception as error:
        return f"*Failed to derive torch.compile-style subgraphs: {error}*"
