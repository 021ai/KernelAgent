"""E1-6 baseline problem, family ``rmsnorm_backward`` (KernelBench-style contract).

Task
----
Backward pass of RMS normalization with an affine weight, given the input, the
per-row inverse RMS and the incoming gradient:

    dxhat = dy * weight
    dx = rstd * (dxhat
                 - x * (dxhat * x).mean(dim=-1, keepdim=True) * rstd ** 2)

for float32 ``x, dy, weight: (ROWS, HIDDEN)`` and ``rstd: (ROWS, 1)`` on the
target device.  This is the rmsnorm_backward family representative: it needs
one row reduction plus three elementwise passes, and eager PyTorch
materialises each intermediate.  A fused kernel keeps the row in registers.

Scope
-----
Backward only, float32, contiguous, affine weight present, no bias gradient,
no autocast.  ``rstd`` is taken as an input (the forward intermediate) rather
than recomputed, so the reference and the kernel compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "rmsnorm_backward"

ROWS = 1024
HIDDEN = 2048


def rmsnorm_backward(
    x: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    """Reference: RMSNorm input gradient, row-wise."""
    dxhat = dy * weight
    mean_dxhat_x = (dxhat * x).mean(dim=-1, keepdim=True)
    return rstd * (dxhat - x * mean_dxhat_x * rstd * rstd)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self,
        x: torch.Tensor,
        dy: torch.Tensor,
        weight: torch.Tensor,
        rstd: torch.Tensor,
    ) -> torch.Tensor:
        return rmsnorm_backward(x, dy, weight, rstd)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    x = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    rstd = 1.0 / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
    return [
        x,
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, dtype=torch.float32),
        rstd,
    ]