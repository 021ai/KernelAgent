"""E1-6 baseline problem, family ``transpose`` (KernelBench-style contract).

Task
----
Batched 2-D transpose of the trailing two dimensions:

    out[b, i, j] = x[b, j, i]

for a float32 ``x: (BATCH, ROWS, COLS)`` on the target device.  This is the
transpose family representative: it is a pure memory-movement problem whose
only lever is the shared-memory tile shape, so it isolates the memory
subsystem from the compute pipeline.

Scope
-----
Forward only, float32, contiguous input, non-square trailing dims (so a
transposed read is genuinely strided), no autocast.  Shapes are kept modest
(``512 x 1024``) so one candidate fits the verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "transpose"

BATCH = 32
ROWS = 512
COLS = 1024


def transpose(x: torch.Tensor) -> torch.Tensor:
    """Reference: batched transpose of the trailing two dimensions."""
    return x.transpose(1, 2).contiguous()


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return transpose(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(BATCH, ROWS, COLS, dtype=torch.float32)]