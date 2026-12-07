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
"""Build the router model request and decode its strategy advice."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .problem_analysis import Complexity
from .prompt_blocks import fenced_source


_SYSTEM = "Return exactly one JSON object. No extra text."
_INSTRUCTIONS = """You are an auto-router for KernelBench deciding the best strategy to minimize wall-clock time while maintaining correctness.
You can choose one of four strategies: 'kernelagent', 'fuser', 'kernel_then_fuser', 'fuser_then_kernel'.

Guidance:
- Use 'kernelagent' for simple/linear op chains (pointwise, pooling, small convs), no attention/conv_transpose, no complex normalization chains, no control flow.
- Use 'fuser' when complex patterns exist: conv_transpose2d, group_norm with conv/pool chains, explicit control flow, long chains (>=4), or multi-branch/residual merges.
- Attention note: A standard scaled-dot-product attention block (Q,K,V + softmax + matmul) can be implemented as a single fused kernel using ZJlabAgent templates; prefer 'kernelagent' for such self-contained attention. If attention is embedded in a larger pipeline (QKV projections + residual + norms or cross-attention), prefer 'fuser'.
- Use 'kernel_then_fuser' if it's likely trivial but uncertainty exists (balance time by trying KA first, then fall back).
- Use 'fuser_then_kernel' if it's likely complex but some chance KA suffices (try fuser first).
- Consider architectural cues: ResNet blocks (conv/bn/relu), UNet/decoder (conv_transpose2d), Transformers (QKV, softmax, matmul/einsum), MLPs, depthwise-separable convs, GroupNorm+activation chains, 1D/3D convs, RNN/LSTM ops.
- Level hint (only if provided for KernelBench): level1 should strongly bias to 'kernelagent' unless complexity triggers; level2/3 more likely 'fuser'. If level_hint is 'unknown', ignore level-based bias.

Examples:
- If features show level1 + ops=['relu','max_pool2d'] + chain_len<=2 => route_strategy='kernelagent'.
- If features show conv_transpose2d present (any level) => route_strategy='fuser'.
- If features show a self-contained SDPA (Q,K,V + softmax + matmul) => route_strategy='kernelagent'.
- If features show attention plus surrounding projections/residual/norm chains => route_strategy='fuser'.
- If features show group_norm with conv and pooling, chain_len>=4 => route_strategy='fuser_then_kernel' with fuser first.
- If uncertain on level2 small GEMM+ReLU, choose 'kernel_then_fuser' with small ka_max_rounds.

Output strictly as a JSON object:
{
  'route_strategy': 'kernelagent'|'fuser'|'kernel_then_fuser'|'fuser_then_kernel',
  'confidence': 0..1,
  'rationale': str,
  'expected_wall_time_s': number?,
  'expected_success_prob': 0..1?,
  'config': {
    'ka_max_rounds': int?, 'ka_num_workers': int?, 'ka_model': str?,
    'fuser_dispatch_jobs': int|'auto'?, 'compose_max_iters': int?, 'fuser_verify': bool?,
    'llm_models': {'extract': str?, 'dispatch': str?, 'compose': str?, 'ka_model': str?}?
  }?
}

"""


def route_messages(problem: Path, source: str, complexity: Complexity) -> list[dict[str, str]]:
    path = str(problem)
    hint = path.lower()
    level = "unknown"
    if "kernelbench" in hint:
        level = next((name for name in ("level3", "level2", "level1") if name in hint), level)
    features = asdict(complexity)
    operation_counts = features.pop("raw_op_names")
    top = sorted(operation_counts.items(), key=lambda item: -item[1])[:10]
    features.update(raw_op_names_top=top, path_hint=path, level_hint=level)
    user = (
        _INSTRUCTIONS
        + "Features:\n" + fenced_source(json.dumps(features, indent=2), "json")
        + "\n\nProblem code:\n" + fenced_source(source, "python") + "\n"
    )
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def parse_route_advice(raw: str) -> tuple[str | None, float | None, dict[str, Any]]:
    info: dict[str, Any] = {"raw": raw}
    if not isinstance(raw, str):
        return None, None, info
    first, last = raw.find("{"), raw.rfind("}")
    candidate = raw[first:last + 1] if 0 <= first < last else raw
    try:
        data = json.loads(candidate)
    except (ValueError, RecursionError):
        return None, None, info
    if not isinstance(data, dict):
        return None, None, info
    route = str(data.get("route_strategy") or data.get("route") or "").strip().lower()
    confidence = data.get("confidence")
    try:
        score = float(confidence) if isinstance(confidence, (int, float)) else None
    except OverflowError:
        return route or None, None, info
    info["parsed"] = data
    return route or None, score, info
