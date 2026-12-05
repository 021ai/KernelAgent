"""E1-6 baseline problem, family ``embedding`` (KernelBench-style contract).

Task
----
Token embedding lookup with a scaled output:

    out = weight[index] * scale

for int64 ``index: (BATCH, SEQ)`` and float32 ``weight: (VOCAB, HIDDEN)`` on
the target device.  This is the embedding family representative: it is a pure
gather, so eager PyTorch pays one kernel launch per call and the access
pattern is scattered.  A kernel can vectorise the row copy and, when the
indices repeat, exploit the reuse.

Scope
-----
Forward only, float32 weight, int64 indices in ``[0, VOCAB)``, contiguous, no
padding index, no per-sample scale, no autocast.  The scale is a Python float
so the reference and the kernel compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "embedding"

BATCH = 32
SEQ = 512
VOCAB = 32000
HIDDEN = 512
SCALE = 1.0


def embedding(index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference: scaled embedding lookup."""
    return weight[index] * SCALE


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return embedding(index, weight)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randint(0, VOCAB, (BATCH, SEQ), dtype=torch.int64),
        torch.randn(VOCAB, HIDDEN, dtype=torch.float32),
    ]