"""E1-6 baseline problem, family ``sigmoid`` (KernelBench-style contract).

Task
----
Logistic sigmoid: ``y = 1 / (1 + exp(-x))`` applied elementwise.

Scope
-----
Pure pointwise transcendental.  Kept separate from ``silu`` on purpose: the
two share a shape but not a reference body, and the family-coverage gate
counts distinct operators, not distinct shapes.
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
KERNELAGENT_OPERATOR_FAMILY = "sigmoid"

ROWS = 512
HIDDEN = 4096


def sigmoid_act(x: torch.Tensor) -> torch.Tensor:
    """Reference: ``sigmoid(x)``."""
    return torch.sigmoid(x)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid_act(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, HIDDEN, dtype=torch.float32)]