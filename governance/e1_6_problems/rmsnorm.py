"""E1-6 baseline problem, family ``rmsnorm`` (KernelBench-style contract).

Task
----
Root-mean-square normalization over the last dimension:

    rms  = sqrt(mean(x ** 2, dim=-1, keepdim=True) + eps)
    out  = x / rms * weight

for a float32 ``x: (ROWS, HIDDEN)`` on the target device.  This is the rmsnorm
family representative: it needs a single reduction per row (no mean
subtraction), so it is strictly cheaper than layernorm and is the canonical
LLM pre-norm.  A fused single-pass kernel removes the intermediate traffic
that eager PyTorch materialises.

Scope
-----
Forward only, float32, contiguous, affine weight present, no bias, no
autocast.  The epsilon is fixed at 1e-6 (the Llama convention) so the
reference and the kernel compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "rmsnorm"

ROWS = 1024
HIDDEN = 2048
EPS = 1e-6


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference: root-mean-square normalization with an affine weight."""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return x / rms * weight


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, weight)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, dtype=torch.float32),
    ]