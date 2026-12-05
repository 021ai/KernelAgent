"""E1-6 baseline problem, family ``argmax`` (KernelBench-style contract).

Task
----
Row-wise argmax over the last dimension, returned as int64:

    out[i] = argmax_j x[i, j]

for a float32 ``x: (ROWS, COLS)`` on the target device.  This is the argmax
family representative: it is a pure reduction that produces an integer index,
so eager PyTorch runs a dedicated reduction kernel and then a second pass to
convert the index.  A kernel can fuse the reduction and the index write, and
can vectorise the comparison tree.

Scope
-----
Forward only, float32 input, int64 output, contiguous, last dimension, no
``keepdim``, no ``dim`` argument, no autocast.  Ties resolve to the lowest
index in both the reference and the kernel (``torch.argmax`` semantics), so
the comparison is exact.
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
KERNELAGENT_OPERATOR_FAMILY = "argmax"

ROWS = 1024
COLS = 4096


def argmax(x: torch.Tensor) -> torch.Tensor:
    """Reference: row-wise argmax over the last dimension."""
    return torch.argmax(x, dim=-1)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, COLS, dtype=torch.float32)]