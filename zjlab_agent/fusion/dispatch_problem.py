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
"""Render the subgraph problem passed from fusion to kernel generation."""

import json
import textwrap
from typing import Any

from zjlab_agent.targets.backends import get_kernel_backend
from zjlab_agent.targets.devices import PlatformConfig

from .reference_code import build_reference, format_shape


_DESCRIPTION = """
        Implement a {backend_label} kernel that computes the following subgraph end-to-end.

        Subgraph ID: {subgraph_id}
        Type: {subgraph_type}
        Data layout: {layout}
        DType: {dtype}
        Target Platform: {platform_name}
        Device String: {device}

        Shapes:
        - input: {first_input}
        {second_input}
        - output: {output_shape}

        Weights (fused): {fused_weights}
        Weights (original): {original_weights}

        Operations in order (with parameters):
        {operations}

        Requirements:
        Backend: {backend_name}
        {contract}
        - kernel_function must accept input tensor(s) and any required weights/bias parameters (match shapes above).
        - Implement the exact semantics of the listed ops in the given order for the provided shapes.
        - Use {layout} layout and {dtype} dtype semantics.
        - Allocate inputs, weights, intermediates, and outputs on device='{device}' and keep them there throughout forward/verification.
        - CPU is acceptable only for metadata, scalars, and export serialization—avoid `.cpu()` or `.to('cpu')` on compute tensors.
        - The test will import kernel_function and compare to the reference implementation below.

        Test tolerance policy (enforced in generated tests):
        - Default tolerances: rtol=1e-3, atol=1e-3.
        - Absolute cap: NEVER exceed rtol=1e-2 or atol=1e-2 in torch.allclose.
        - For float16/bfloat16 inputs: use rtol=1e-2, atol=1e-2 at most (do not go higher).
        - Include a one-line comment if you relax from default; never exceed the cap.

        Reference PyTorch implementation (exact semantics to match):
"""
_CONTRACTS = {
    "musa": textwrap.dedent("""
        - Return exactly four FILE blocks: kernel.py, binding.cpp, kernel.mu, and setup.py.
        - kernel.py must expose kernel_function and load the extension built from setup.py.
        - binding.cpp contains PyTorch binding and launch glue only; computation belongs in kernel.mu.
        - setup.py must use torch_musa.utils.musa_extension.MUSAExtension and BuildExtension.
        - Keep all compute tensors and synchronization on torch.musa.
        """).strip(),
    "triton": textwrap.dedent("""
        - Return a complete Python file with a @triton.jit kernel and a wrapper function named kernel_function(...).
        """).strip(),
}


def _input_shapes(item: dict[str, Any]) -> tuple[str, str]:
    inputs = item.get("inputs")
    if not isinstance(inputs, list):
        return format_shape(item.get("input_shape")), ""
    first = format_shape(inputs[0])
    second = "- input2: " + format_shape(inputs[1]) if len(inputs) > 1 else ""
    return first, second


def _weight_metadata(weights: Any) -> str:
    return json.dumps(weights, indent=2) if isinstance(weights, dict) else "null"


def _original_source(item: dict[str, Any]) -> str:
    source = item.get("source") or {}
    if not isinstance(source, dict) or not source.get("code"):
        return ""
    module = source.get("module", "Model")
    snippet = str(source["code"])
    return f"\nOriginal source snippet ({module}):\n```python\n{snippet}\n```\n"


def render_subgraph_problem(
    item: dict[str, Any], target_platform: PlatformConfig, kernel_backend: str = "triton",
) -> str:
    reference, _ = build_reference(item)
    backend = get_kernel_backend(kernel_backend)
    first_input, second_input = _input_shapes(item)
    description = _DESCRIPTION.format(
        backend_label=backend.display_name,
        backend_name=backend.name,
        subgraph_id=str(item.get("id", "unknown")),
        subgraph_type=str(item.get("type", "")),
        layout=item.get("data_layout") or "NCHW",
        dtype=item.get("dtype") or "float32",
        platform_name=target_platform.name,
        device=target_platform.device_string,
        first_input=first_input,
        second_input=second_input,
        output_shape=format_shape(item.get("output_shape")),
        fused_weights=_weight_metadata(item.get("weights_fused")),
        original_weights=_weight_metadata(item.get("weights_original")),
        operations=json.dumps(item.get("ops", []), indent=2),
        contract=_CONTRACTS.get(backend.name, _CONTRACTS["triton"]),
    )
    return textwrap.dedent(description).strip() + f"\n\n```python\n{reference}```\n{_original_source(item)}"
