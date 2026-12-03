"""E1-6 baseline problem, family ``attention`` (KernelBench-style contract).

Task
----
Single-head scaled dot-product attention without a mask:

    scores = (q @ k.transpose(-1, -2)) * scale
    out    = softmax(scores, dim=-1) @ v

for float32 ``q, k, v: (BATCH, SEQ, HEAD_DIM)`` on the target device, with
``scale = 1 / sqrt(HEAD_DIM)``.  This is the attention family representative:
it is the only family here that chains a GEMM, a row reduction and a second
GEMM, so a fused kernel can keep the score matrix in registers/shared memory
instead of round-tripping it through global memory.

Scope
-----
Forward only, float32, single head, no mask, no dropout, no causal structure,
no autocast.  Shapes are kept small (``SEQ=512``) so the materialised score
matrix stays modest and one candidate fits the verification timeout.
"""

import math

import torch

# Explicit optimization target: the case-suite verifier and the benchmark
# contract must agree on the direction, otherwise the coverage gate rejects
# every measured suite score.
KERNELAGENT_OPTIMIZATION_TARGET = "forward"

# Explicit operator family: the keyword scan in ``_semantic_type`` is a
# first-match over the reference body, so a family whose reference calls
# ``torch.matmul``/``softmax`` internally would be misclassified and the
# family-coverage gate would under-count distinct operators.
KERNELAGENT_OPERATOR_FAMILY = "attention"

BATCH = 8
SEQ = 512
HEAD_DIM = 64


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Reference: unmasked single-head scaled dot-product attention."""
    scale = 1.0 / math.sqrt(HEAD_DIM)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(shifted)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return torch.matmul(weights, v)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return attention(q, k, v)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(BATCH, SEQ, HEAD_DIM, dtype=torch.float32),
        torch.randn(BATCH, SEQ, HEAD_DIM, dtype=torch.float32),
        torch.randn(BATCH, SEQ, HEAD_DIM, dtype=torch.float32),
    ]