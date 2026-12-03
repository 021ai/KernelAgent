"""E1-6 baseline problem, family ``softmax`` (KernelBench-style contract).

Task
----
Row-wise softmax over the last dimension:

    out = exp(x - max(x)) / sum(exp(x - max(x)))

for a float32 ``x: (ROWS, COLS)`` on the target device.  This is the softmax
family representative: it is memory bound, needs a max pass and a sum pass per
row, and a fused single-pass kernel can remove the intermediate traffic that
eager PyTorch materialises.

Scope
-----
Forward only, float32, contiguous, no mask, no autocast.  The max subtraction
is written explicitly so the reference and the kernel compare the same
expression (a kernel that skips it would overflow on large logits).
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
KERNELAGENT_OPERATOR_FAMILY = "softmax"

ROWS = 1024
COLS = 4096


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Reference: numerically stable row-wise softmax."""
    shifted = x - x.max(dim=-1, keepdim=True).values
    exp = torch.exp(shifted)
    return exp / exp.sum(dim=-1, keepdim=True)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, COLS, dtype=torch.float32)]