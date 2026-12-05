"""E1-6 baseline problem, family ``cross_entropy`` (KernelBench-style contract).

Task
----
Unreduced softmax cross-entropy over the class dimension:

    log_probs = log_softmax(logits, dim=-1)
    loss      = -log_probs[range(ROWS), target]

for float32 ``logits: (ROWS, CLASSES)`` and int64 ``target: (ROWS,)`` on the
target device.  This is the cross_entropy family representative: eager
PyTorch materialises the full log-softmax matrix and then gathers one column
per row, so a fused kernel can keep the row max and the log-sum-exp in
registers and never write the ``(ROWS, CLASSES)`` intermediate.

Scope
-----
Forward only, float32 logits, int64 targets in ``[0, CLASSES)``, contiguous,
no label smoothing, no class weights, no autocast.  The reduction is left
unreduced (``reduction="none"``) so the comparison surface is one value per
row instead of a single scalar.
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
KERNELAGENT_OPERATOR_FAMILY = "cross_entropy"

ROWS = 1024
CLASSES = 4096


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reference: per-row softmax cross-entropy, no reduction."""
    return torch.nn.functional.cross_entropy(logits, target, reduction="none")


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cross_entropy(logits, target)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(ROWS, CLASSES, dtype=torch.float32),
        torch.randint(0, CLASSES, (ROWS,), dtype=torch.int64),
    ]