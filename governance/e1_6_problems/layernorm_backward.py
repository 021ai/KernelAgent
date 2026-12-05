"""E1-6 baseline problem, family ``layernorm_backward`` (KernelBench-style contract).

Task
----
Backward pass of layer normalization with affine parameters, given the
normalized input, the per-row inverse standard deviation and the incoming
gradient:

    xhat = (x - mean) * rstd
    dxhat = dy * weight
    dx = rstd * (dxhat
                 - dxhat.mean(dim=-1, keepdim=True)
                 - xhat * (dxhat * xhat).mean(dim=-1, keepdim=True))

for float32 ``xhat, dy, weight, rstd: (ROWS, HIDDEN)`` (``rstd`` broadcast
over the last dimension) on the target device.  This is the
layernorm_backward family representative: it needs two row reductions and
three elementwise passes, so eager PyTorch round-trips the row through global
memory several times while a fused kernel keeps it in registers.

Scope
-----
Backward only, float32, contiguous, affine weight present, no bias gradient,
no autocast.  ``xhat`` and ``rstd`` are taken as inputs (the forward
intermediates) rather than recomputed, so the reference and the kernel
compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "layernorm_backward"

ROWS = 1024
HIDDEN = 2048


def layernorm_backward(
    xhat: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    """Reference: layernorm input gradient, row-wise."""
    dxhat = dy * weight
    mean_dxhat = dxhat.mean(dim=-1, keepdim=True)
    mean_dxhat_xhat = (dxhat * xhat).mean(dim=-1, keepdim=True)
    return rstd * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self,
        xhat: torch.Tensor,
        dy: torch.Tensor,
        weight: torch.Tensor,
        rstd: torch.Tensor,
    ) -> torch.Tensor:
        return layernorm_backward(xhat, dy, weight, rstd)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    x = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    xhat = (x - mean) / torch.sqrt(var + 1e-5)
    rstd = 1.0 / torch.sqrt(var + 1e-5)
    return [
        xhat,
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, dtype=torch.float32),
        rstd,
    ]