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
"""Build composition and refinement messages for both kernel backends."""

from __future__ import annotations

import json
import textwrap
from typing import Any, TYPE_CHECKING

from zjlab_agent.targets.backends import KernelBundle
from .prompt_blocks import fenced_source

if TYPE_CHECKING:
    from zjlab_agent.targets.devices import PlatformConfig
    from .stages.compose import KernelItem


def summarize_subgraphs(subgraphs: list[dict[str, Any]]) -> str:
    def summary(item: dict[str, Any]) -> str:
        identity = str(item.get("id", "unknown"))
        operator = str(item.get("type", ""))
        layout = item.get("data_layout") or "NCHW"
        dtype = item.get("dtype") or "float32"
        inputs = item.get("inputs")
        if inputs is None:
            inputs = item.get("input_shape")
        output = item.get("output_shape")
        ops = item.get("ops") or []
        try:
            rendered = json.dumps(ops)
        except Exception:
            rendered = str(ops)
        return f"- ID={identity} type={operator} layout={layout} dtype={dtype} inputs={inputs}, output={output}\n  ops={rendered[:400]}"

    return "\n".join(map(summary, subgraphs))


def build_composition_prompt(
    problem_code: str,
    subgraphs: list[dict[str, Any]],
    kernel_items: list[KernelItem],
    target_platform: PlatformConfig,
) -> str:
    """Create a single user message to instruct composition by the LLM."""
    # Provide a succinct summary of subgraphs up front
    sg_summary = summarize_subgraphs(subgraphs)

    kernels_section = "\n".join(
        f"### Subgraph {item.subgraph_id}\n{fenced_source(item.code, 'python')}\n"
        for item in kernel_items
    )
    platform_guidance = target_platform.guidance_block

    guidance = textwrap.dedent(
        f"""
        You are given:
        - The original problem file (PyTorch module and helpers).
        - A decomposition of the model into fusable subgraphs with exact shapes.
        - Working Triton kernels generated for some subgraphs.

        TARGET PLATFORM: {target_platform.name}
        DEVICE STRING: {target_platform.device_string}
        {platform_guidance}

        Task:
        - Compose an end-to-end Triton implementation that matches the original
          model's forward pass for the provided shapes. You may inline, adapt,
          or reuse the given subgraph kernels. Prefer fusing into as few kernel
          launches as possible while preserving exact numerical semantics.

        Hard requirements:
        - Return ONE complete Python file only, fenced as a single ```python block.
        - Allocate inputs, weights, intermediates, and outputs on device='{target_platform.device_string}' and keep them there throughout forward/verification.
        - CPU is acceptable only for metadata, scalars, and export serialization—avoid `.cpu()` or `.to('cpu')` on compute tensors.
        - Provide at least one @triton.jit kernel and a top-level Python wrapper
          named kernel_function(...). This wrapper must accept the same primary
          input tensor(s) as the model and any required weights/biases with shapes
          implied by the problem; it should orchestrate Triton kernel(s) and
          return the final output tensor.
        - No PyTorch math path: kernel_function MUST compute the final outputs
          using your Triton kernels only. Do NOT implement or fall back to
          torch.nn / torch.nn.functional / torch.* ops
          sigmoid, etc.) for producing the final result. Using PyTorch for
          reference comparisons is allowed only inside the self-test.
        - Use the data layout and dtype semantics indicated by subgraphs, defaulting
          to NCHW + float32 if unspecified. Respect stride/padding/dilation/groups,
          and exact op order.
        - Numerical equivalence: include a self-test (test_kernel or run_tests)
          that compares your Triton-based result to a PyTorch reference computed
          from the original problem code below (use get_init_inputs() and
          get_inputs() if present to instantiate the Model). The test must print
          'PASS' on success and exit with code 0. Use allclose with rtol<=1e-3,
          atol<=1e-3 for fp32; for fp16/bf16 allow up to 2e-2.
        - No imports beyond torch, triton, triton.language as tl, and stdlib. No I/O.
        - Do NOT monkey-patch PyTorch device functions or torch.cuda.is_available()
        - Do NOT manipulate TRITON_BACKENDS environment variable
        - Do NOT disable or mock XPU/CUDA drivers

        Implementation tips:
        - If merging multiple subgraphs, ensure intermediate tensor shapes match.
        - Hoist constant weights or parameters to avoid reloading per block.
        - Use tl.load/tl.store with masks for boundary conditions.
        - Favor coalesced memory access; tile by blocks; compute grid from shape.
        - Common Triton pitfalls to avoid:
          * Do NOT call tl.broadcast on Python scalars; tl.maximum(x, 0.0) works.
          * Prefer scalar constants directly in elementwise ops (no explicit broadcast needed).
          * Keep BLOCK_SIZE power-of-two; mask stores at tail.
        """
    ).strip()

    return "\n".join((
        guidance, "", "SUBGRAPHS (summary):", sg_summary, "",
        "ORIGINAL PROBLEM FILE:", fenced_source(problem_code, "python"), "",
        "SUBGRAPH KERNELS (reference implementations):", kernels_section, "",
        "Return only one fenced Python code block with your final composed implementation.",
    ))


def build_refinement_prompt(
    problem_code: str,
    subgraphs: list[dict[str, Any]],
    kernel_items: list[KernelItem],
    previous_code: str,
    error_info: dict[str, str],
    target_platform: PlatformConfig,
) -> str:
    """Prompt the LLM to refine the previously produced code based on errors."""
    err_tail = error_info.get("stderr_tail", "")
    out_tail = error_info.get("stdout_tail", "")

    guidance = textwrap.dedent(
        f"""
        You previously produced a composed Triton implementation, but it failed
        to run/compile. Analyze the ERROR_CONTEXT below and re-emit the entire
        corrected single-file implementation as one ```python block.

        TARGET PLATFORM: {target_platform.name}
        DEVICE STRING: {target_platform.device_string}

        Requirements remain the same. Additionally:
        - Fix any Triton compilation/runtime errors. For scalar constants in
          elementwise ops (e.g., ReLU), do not use tl.broadcast. Use direct
          scalars like 0.0 in tl.maximum(x, 0.0).
        - Keep function name kernel_function(...) unchanged and retain the
          self-test that prints PASS on success and exits 0.
        - Do NOT reintroduce any PyTorch math path in kernel_function. The final
          outputs must be computed via your Triton kernels only (no fallback to
          torch.nn / torch.nn.functional ops).
        - Return the complete corrected file; do not send diffs.
        """
    ).strip()

    errors = ["ERROR_CONTEXT (stderr tail):\n" + fenced_source(err_tail)]
    if out_tail.strip():
        errors.append("STDOUT tail:\n" + fenced_source(out_tail))
    return "\n".join((
        guidance, "", *errors, "",
        "ORIGINAL PROBLEM FILE:\n" + fenced_source(problem_code, "python"), "",
        "SUBGRAPHS (summary):\n" + summarize_subgraphs(subgraphs), "",
        "PREVIOUS_ATTEMPT:\n" + fenced_source(previous_code, "python"), "",
        "Return only one fenced Python code block with the corrected implementation.",
    ))


def _render_bundle_for_prompt(item: KernelItem) -> str:
    return KernelBundle(item.files).render_for_prompt()


def build_musa_composition_prompt(
    problem_code: str,
    subgraphs: list[dict[str, Any]],
    kernel_items: list[KernelItem],
    target_platform: PlatformConfig,
) -> str:
    sections = []
    for item in kernel_items:
        sections.append(
            f"### Subgraph {item.subgraph_id}\n{_render_bundle_for_prompt(item)}"
        )
    return textwrap.dedent(
        f"""
        You are given the original PyTorch problem, a list of exact fusable
        subgraphs, and native MUSA bundles that implement individual subgraphs.

        TARGET PLATFORM: {target_platform.name}
        DEVICE STRING: {target_platform.device_string}

        Compose one end-to-end native MUSA implementation for the original
        model. You may reuse the subgraph algorithms, but emit one coherent
        extension rather than importing multiple subgraph setup modules.

        Hard requirements:
        - Return exactly four FILE blocks and no prose: kernel.py, binding.cpp,
          kernel.mu, and setup.py.
        - kernel.py must expose kernel_function with the original input/weight
          contract and load the extension built by setup.py.
        - binding.cpp contains only PyTorch binding and launch dispatch glue.
        - All numerical work must be implemented in kernel.mu. Do not replace
          it with torch.nn, torch.nn.functional, or eager tensor math.
        - setup.py must use torch_musa.utils.musa_extension.MUSAExtension and
          BuildExtension.
        - Keep tensors and synchronization on torch.musa and never use
          torch.cuda APIs.
        - When kernel.py is executed directly it must run a self-test based on
          get_init_inputs()/get_inputs() from the original problem. Inline the
          required reference code in kernel.py; do not import an external
          problem file. Print PASS on success and exit with code 0.

        ORIGINAL PROBLEM:
        ```python
        {problem_code}
        ```

        SUBGRAPHS:
        {json.dumps(subgraphs, indent=2)}

        SUBGRAPH BUNDLES:
        {chr(10).join(sections)}

        Return only the four FILE blocks.
        """
    ).strip()


def build_musa_refinement_prompt(
    problem_code: str,
    subgraphs: list[dict[str, Any]],
    previous_bundle: KernelBundle,
    error_info: dict[str, str],
    target_platform: PlatformConfig,
) -> str:
    return textwrap.dedent(
        f"""
        Repair the native MUSA bundle below after its self-test failed. Return
        the complete corrected bundle as exactly four FILE blocks and no prose.

        TARGET PLATFORM: {target_platform.name}
        ERROR STDOUT:
        ```
        {error_info.get("stdout", "")[-4000:]}
        ```
        ERROR STDERR:
        ```
        {error_info.get("stderr", "")[-4000:]}
        ```

        Preserve kernel_function's public contract. Keep computation in
        kernel.mu, retain MUSAExtension in setup.py, and keep all tensors on
        torch.musa. Inline the original-problem reference needed by the
        self-test; kernel.py must print PASS on success.

        ORIGINAL PROBLEM:
        ```python
        {problem_code}
        ```

        SUBGRAPHS:
        {json.dumps(subgraphs, indent=2)}

        CURRENT BUNDLE:
        {previous_bundle.render_for_prompt()}

        Return only FILE blocks for kernel.py, binding.cpp, kernel.mu, setup.py.
        """
    ).strip()
