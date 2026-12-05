"""E1-6 baseline problem, family ``silu`` (KernelBench-style contract).

Task
----
SiLU (a.k.a. swish) activation: ``y = x * sigmoid(x)`` applied elementwise.

Scope
-----
Pure pointwise.  No reduction, no cross-lane communication, so a correct
kernel is a single load / compute / store per element.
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
KERNELAGENT_OPERATOR_FAMILY = "silu"

ROWS = 512
HIDDEN = 4096


def silu(x: torch.Tensor) -> torch.Tensor:
    """Reference: ``x * sigmoid(x)``."""
    return x * torch.sigmoid(x)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return silu(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, HIDDEN, dtype=torch.float32)]