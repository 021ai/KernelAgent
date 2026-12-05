"""E1-6 baseline problem, family ``softmax_backward`` (KernelBench-style contract).

Task
----
Backward pass of row-wise softmax, given the forward output and the incoming
gradient:

    dx = y * (dy - sum(dy * y, dim=-1, keepdim=True))

for float32 ``y, dy: (ROWS, COLS)`` on the target device.  This is the
softmax_backward family representative: it is the classic "reduction inside a
pointwise op" pattern, so eager PyTorch materialises the ``dy * y`` product
and the row sum before the final multiply.  A fused kernel reads both inputs
once and writes one output.

Scope
-----
Backward only, float32, contiguous, no mask, no autocast.  ``y`` is taken as
an input (the forward output) rather than recomputed, so the reference and
the kernel compare the same expression.
"""

import torch

# Explicit optimization target: the case-suite verifier and the benchmark
# contract must agree on the direction, otherwise the coverage gate rejects
# every measured suite score.
KERNELAGENT_OPTIMIZATION_TARGET = "backward"

# Explicit operator family: the keyword scan in ``_semantic_type`` is a
# first-match over the reference body, so a family whose reference calls
# ``torch.matmul``/``softmax`` internally would be misclassified and the
# family-coverage gate would under-count distinct operators.
KERNELAGENT_OPERATOR_FAMILY = "softmax_backward"

ROWS = 1024
COLS = 4096


def softmax_backward(y: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Reference: softmax Jacobian-vector product, row-wise."""
    return y * (dy - (dy * y).sum(dim=-1, keepdim=True))


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, y: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        return softmax_backward(y, dy)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    y = torch.softmax(torch.randn(ROWS, COLS, dtype=torch.float32), dim=-1)
    dy = torch.randn(ROWS, COLS, dtype=torch.float32)
    return [y, dy]