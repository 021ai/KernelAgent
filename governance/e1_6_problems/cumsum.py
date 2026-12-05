"""E1-6 baseline problem, family ``cumsum`` (KernelBench-style contract).

Task
----
Inclusive prefix sum along the last dimension:

    out[i, j] = sum_{k <= j} x[i, k]

for a float32 ``x: (ROWS, COLS)`` on the target device.  This is the cumsum
family representative: it is a sequential scan, so eager PyTorch runs a
dedicated scan kernel with limited parallelism along the row.  A kernel can
use a blocked two-level scan (per-block partial sums, then a block-offset
pass) to expose more parallelism.

Scope
-----
Forward only, float32, contiguous, inclusive scan, last dimension, no
exclusive variant, no autocast.  The reference is written as an explicit
``torch.cumsum`` so the reference and the kernel compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "cumsum"

ROWS = 1024
COLS = 4096


def cumsum(x: torch.Tensor) -> torch.Tensor:
    """Reference: inclusive prefix sum along the last dimension."""
    return torch.cumsum(x, dim=-1)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cumsum(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, COLS, dtype=torch.float32)]