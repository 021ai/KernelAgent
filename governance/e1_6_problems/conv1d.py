"""E1-6 baseline problem, family ``conv1d`` (KernelBench-style contract).

Task
----
Valid 1-D convolution: ``y[b, oc, t] = bias[oc] + sum_{ic, k} w[oc, ic, k] *
x[b, ic, t + k]`` with ``stride=1`` and no padding.

Scope
-----
``LENGTH`` is chosen so the output length ``LENGTH - KERNEL + 1`` is a round
number, which keeps the tiling arithmetic in the kernel free of a tail case.
"""

import torch

# Explicit optimization target: the case-suite verifier and the benchmark
# contract must agree on the direction, otherwise the coverage gate rejects
# every measured suite score.
KERNELAGENT_OPTIMIZATION_TARGET = "forward"

# Explicit operator family: the keyword scan in ``_semantic_type`` is a
# first-match over the reference body, so a family whose reference calls
# ``torch.matmul``/``softmax`` internally would be misclassified and the
# family-coverage gate would under-count distinct operators.
KERNELAGENT_OPERATOR_FAMILY = "conv1d"

BATCH = 8
CHANNELS = 32
LENGTH = 1024
OUT_CHANNELS = 64
KERNEL = 3


def conv1d_valid(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Reference: valid 1-D convolution, stride 1, no padding."""
    return torch.nn.functional.conv1d(x, weight, bias, stride=1, padding=0)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        return conv1d_valid(x, weight, bias)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    x = torch.randn(BATCH, CHANNELS, LENGTH, dtype=torch.float32)
    # Scaled down so the fp32 accumulation over CHANNELS * KERNEL terms stays
    # well inside the default tolerance instead of drifting on its own.
    weight = torch.randn(OUT_CHANNELS, CHANNELS, KERNEL, dtype=torch.float32) * 0.1
    bias = torch.randn(OUT_CHANNELS, dtype=torch.float32) * 0.1
    return [x, weight, bias]