"""E1-6 baseline problem, family ``elementwise`` (KernelBench-style contract).

Task
----
Fused SwiGLU epilogue:

    out = silu(gate) * up          with silu(x) = x * sigmoid(x)

for two contiguous float32 tensors of shape ``(ROWS, HIDDEN)`` on the target
device.  This is the elementwise family representative and reuses the
``swiglu_musa`` / ``smoke_problems/musa.py`` case (the E1-6 spec explicitly
allows that), shrunk to 512x4096 so one candidate fits the time budget.

Scope
-----
Forward only, float32, no bias, no transpose, no autocast.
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
KERNELAGENT_OPERATOR_FAMILY = "elementwise"

ROWS = 512
HIDDEN = 4096


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference: ``out = silu(gate) * up``."""
    return torch.nn.functional.silu(gate) * up


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return swiglu(gate, up)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    torch.manual_seed(0)
    return [
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
    ]
