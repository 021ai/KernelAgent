"""E1-6 baseline problem, family ``matmul`` (KernelBench-style contract).

Task
----
``out = a @ b`` for float32 ``a: (M, K)`` and ``b: (K, N)`` on the target
device.  This is the GEMM family representative: it is compute bound and is
the one operator family where the MUSA tensor-core path (and tiling) has real
headroom over the eager ``mublas`` call.

Scope
-----
Forward only, float32, contiguous, no bias, no transpose, no autocast.  The
shape is fixed and modest (512x512x512) so one candidate stays well inside the
verification timeout on a shared node.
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
KERNELAGENT_OPERATOR_FAMILY = "matmul"

M = 512
N = 512
K = 512


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference: plain 2-D matrix multiplication."""
    return a @ b


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return matmul(a, b)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(M, K, dtype=torch.float32),
        torch.randn(K, N, dtype=torch.float32),
    ]
