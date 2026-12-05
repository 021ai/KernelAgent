"""E1-6 baseline problem, family ``tanh`` (KernelBench-style contract).

Task
----
Hyperbolic tangent activation: ``y = tanh(x)`` applied elementwise.

Scope
-----
Pure pointwise transcendental.  The reference is a single ``torch.tanh`` call,
so the kernel is memory-bound and the only real lever is vectorised access.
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
KERNELAGENT_OPERATOR_FAMILY = "tanh"

ROWS = 512
HIDDEN = 4096


def tanh_act(x: torch.Tensor) -> torch.Tensor:
    """Reference: ``tanh(x)``."""
    return torch.tanh(x)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tanh_act(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, HIDDEN, dtype=torch.float32)]