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
"""Prompt for extracting shape signatures from a fused model."""

from .prompt_blocks import fenced_source


_SHAPE_INSTRUCTIONS = r"""You are given:
- The original problem (PyTorch).
- A fused refactor produced by Fuser (PyTorch subgraph modules).
Task: Identify every unique subgraph by exact shape signature and emit a JSON array matching this schema (and only this schema):
{
  "id": <string>,
  "type": <string>,
  "data_layout": <\"NCHW\"|\"NHWC\"|null>,
  "dtype": <string|null>,
  "ops": [ {"op": <string>, ... op-specific fields ... } ],
  "input_shape": [<int|sym>, ...]  // OR \"inputs\": [[...], [...]] for multi-input
  "output_shape": [<int|sym>, ...],
  "weights_fused": { <name>: [<int|sym>, ...], ... } | null,
  "weights_original": { <name>: [<int|sym>, ...], ... } | null,
  "count": <int>,
  "where": <string>,
  "source": { "module": <string>, "code": <string> }
}
Notes:
- Treat any shape difference (inputs/outputs/weights) as a distinct subgraph. Count occurrences.
- Populate op-specific fields for conv/pool/linear, e.g., kernel_size/stride/padding/groups, bn_fused, output_size, start_dim.
- Include both weights_original (pre-fusion params like BN gamma/beta/running stats) and weights_fused (post-fusion conv/bias). Use null if not applicable.
- Provide a short "where" string (e.g., 'Model.forward stem' or 'layer2.block3.conv').
- Provide "source" with the smallest contiguous code snippet implementing the subgraph.
- Use data_layout and dtype when clear (default conv layout is NCHW).
- For binary ops like residual add, use "inputs": [[...],[...]].
- Prefer concrete integers from get_inputs() shapes in the problem; otherwise use symbols like B, H, W."""
_OUTPUT_INSTRUCTIONS = "Now return only one fenced JSON block containing the array. No prose."


def build_shape_prompt(fused_code: str, problem_code: str) -> tuple[str, str]:
    sections = (
        _SHAPE_INSTRUCTIONS,
        "PROBLEM_FILE:\n" + fenced_source(problem_code, "python"),
        "FUSED_CODE:\n" + fenced_source(fused_code, "python"),
        _OUTPUT_INSTRUCTIONS,
    )
    return "Return a single JSON array only.", "\n\n".join(sections)
