"""E1-6 baseline problem, family ``causal_attention`` (KernelBench-style contract).

Task
----
Single-head scaled dot-product attention with a causal mask:

    scores = (q @ k.transpose(-1, -2)) * scale
    scores = where(row >= col, scores, -inf)
    out    = softmax(scores, dim=-1) @ v

for float32 ``q, k, v: (BATCH, SEQ, HEAD_DIM)`` on the target device, with
``scale = 1 / sqrt(HEAD_DIM)``.  This is the causal_attention family
representative: the mask makes roughly half the score matrix dead, so a
kernel that skips the upper triangle does about half the FLOPs of the dense
``attention`` family.  Eager PyTorch still computes and materialises the full
matrix.

Scope
-----
Forward only, float32, single head, causal (lower-triangular) mask, no
dropout, no sliding window, no autocast.  Shapes are kept small (``SEQ=512``)
so the materialised score matrix stays modest and one candidate fits the
verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "causal_attention"

BATCH = 8
SEQ = 512
HEAD_DIM = 64


def causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Reference: causal single-head scaled dot-product attention."""
    scale = 1.0 / math.sqrt(HEAD_DIM)
    scores = (q @ k.transpose(-1, -2)) * scale
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return causal_attention(q, k, v)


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