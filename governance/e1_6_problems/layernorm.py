"""E1-6 baseline problem, family ``layernorm`` (KernelBench-style contract).

Task
----
Layer normalization over the last dimension with affine parameters:

    mean = x.mean(dim=-1, keepdim=True)
    var  = x.var(dim=-1, unbiased=False, keepdim=True)
    out  = (x - mean) / sqrt(var + eps) * weight + bias

for a float32 ``x: (ROWS, HIDDEN)`` on the target device.  This is the
layernorm family representative: it is memory bound, needs two reductions per
row plus two elementwise affine passes, and a fused single-pass kernel can
remove the intermediate traffic that eager PyTorch materialises.

Scope
-----
Forward only, float32, contiguous, affine parameters present, no autocast.
The epsilon is fixed at 1e-5 so the reference and the kernel compare the same
expression.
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
KERNELAGENT_OPERATOR_FAMILY = "layernorm"

ROWS = 1024
HIDDEN = 2048
EPS = 1e-5


def layernorm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Reference: per-row zero-mean unit-variance normalization + affine."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    normalized = (x - mean) / torch.sqrt(var + EPS)
    return normalized * weight + bias


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        return layernorm(x, weight, bias)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, dtype=torch.float32),
    ]