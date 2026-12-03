"""E1-6 baseline problem, family ``group_gemm`` (KernelBench-style contract).

Task
----
Grouped GEMM (mixture-of-experts style): ``GROUPS`` independent GEMMs sharing
one input matrix but each with its own weight:

    out[g] = x @ weight[g]

for float32 ``x: (M, K)`` and ``weight: (GROUPS, K, N)`` on the target
device.  This is the group_gemm family representative: the naive form is a
Python loop of ``GROUPS`` small GEMMs, so a kernel can batch them into one
launch and amortise the per-GEMM overhead.

Scope
-----
Forward only, float32, contiguous, uniform group sizes (no ragged offsets), no
bias, no autocast.  Shapes are kept small (``M=512, K=512, N=512``) so the
loop form is genuinely launch-bound and one candidate fits the verification
timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "group_gemm"

GROUPS = 8
M = 512
K = 512
N = 512


def group_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference: one GEMM per group, stacked along a new leading dim."""
    return torch.stack([x @ weight[g] for g in range(GROUPS)], dim=0)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return group_gemm(x, weight)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(M, K, dtype=torch.float32),
        torch.randn(GROUPS, K, N, dtype=torch.float32),
    ]