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

"""Resolve device specifications and list supported NVIDIA models."""

import logging
from typing import Any

from zjlab_agent.diagnostics.signals.gpu_specs_database import GPU_SPECS_DATABASE

logger = logging.getLogger("zjlab_agent.diagnostics.signals.gpu_specs")


def gpu_names() -> list[str]:
    return sorted(GPU_SPECS_DATABASE)


def require_gpu_name(
    name: str | None, parameter: str, *, detail: str = "(e.g. 'NVIDIA H100 NVL 94GB')",
) -> str:
    """Validate the CUDA device identifier before catalog lookup."""
    if not name:
        raise ValueError(f"{parameter} is required {detail}")
    return name


def get_gpu_specs(gpu_name: str) -> dict[str, Any] | None:
    """Return an independent copy of a catalog entry for an exact name."""
    specs = GPU_SPECS_DATABASE.get(gpu_name)
    if specs is None:
        logger.warning(
            "Unknown GPU: '%s'. Disable Optimization. Available GPUs: %s",
            gpu_name, ", ".join(GPU_SPECS_DATABASE),
        )
        return None
    return dict(specs)


def main() -> None:
    print("GPU Specifications Module")
    print("=" * 60)

    # Show all available GPUs
    print("Available GPU specifications in database:")
    for gpu_name in gpu_names():
        print(f"  - {gpu_name}")

    # Example usage
    print(f"\n{'=' * 60}")
    example_gpu = "NVIDIA A100 SXM4 80GB"
    specs = get_gpu_specs(example_gpu)
    if specs:
        print(f"\nExample specs for {example_gpu}:")
        print(f"  - Peak Memory Bandwidth: {specs['peak_memory_bw_gbps']} GB/s")
        print(f"  - Peak FP32 Performance: {specs['peak_fp32_tflops']} TFLOPS")
        print(f"  - SM Count: {specs['sm_count']}")
