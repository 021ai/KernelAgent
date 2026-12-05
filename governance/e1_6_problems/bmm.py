"""E1-6 baseline problem, family ``bmm`` (KernelBench-style contract).

Task
----
Batched matrix multiplication:

    out[b] = a[b] @ c[b]

for float32 ``a: (BATCH, M, K)`` and ``c: (BATCH, K, N)`` on the target
device.  This is the bmm family representative: it is compute bound but the
per-batch GEMMs are small, so eager PyTorch pays a launch per batch and the
tiling is chosen for the largest shape.  A kernel can pick a batch-aware tile
and keep the operands resident across the batch loop.

Scope
-----
Forward only, float32, contiguous, no bias, no transpose, no broadcasting, no
autocast.  The shape is fixed and modest (``BATCH=16, 256x256x256``) so one
candidate stays well inside the verification timeout on a shared node.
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
KERNELAGENT_OPERATOR_FAMILY = "bmm"

BATCH = 16
M = 256
K = 256
N = 256


def bmm(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Reference: batched matrix multiplication."""
    return torch.bmm(a, c)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return bmm(a, c)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(BATCH, M, K, dtype=torch.float32),
        torch.randn(BATCH, K, N, dtype=torch.float32),
    ]