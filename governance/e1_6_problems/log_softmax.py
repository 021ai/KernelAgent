"""E1-6 baseline problem, family ``log_softmax`` (KernelBench-style contract).

Task
----
Row-wise log-softmax over the last dimension:

    shifted = x - max(x)
    out     = shifted - log(sum(exp(shifted)))

for a float32 ``x: (ROWS, COLS)`` on the target device.  This is the
log_softmax family representative: unlike ``softmax`` it must keep the
shifted logits alive after the normaliser is known, so eager PyTorch writes
the ``(ROWS, COLS)`` intermediate twice.  A fused kernel can hold one row in
registers and emit the result in a single pass.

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
KERNELAGENT_OPERATOR_FAMILY = "log_softmax"

ROWS = 1024
COLS = 4096


def log_softmax(x: torch.Tensor) -> torch.Tensor:
    """Reference: numerically stable row-wise log-softmax."""
    shifted = x - x.max(dim=-1, keepdim=True).values
    return shifted - torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, COLS, dtype=torch.float32)]