"""E1-6 baseline problem, family ``gelu_backward`` (KernelBench-style contract).

Task
----
Backward pass of the exact (erf-based) GELU.  Given the upstream gradient
``dy`` and the forward input ``x``, produce
``dx = dy * (Phi(x) + x * phi(x))`` where ``Phi`` is the standard normal CDF
and ``phi`` its density.

Scope
-----
Pure pointwise.  ``x`` is supplied directly instead of being recomputed from a
forward output, so the kernel does not have to invert the activation.
"""

import math

import torch

# Explicit optimization target: the case-suite verifier and the benchmark
# contract must agree on the direction, otherwise the coverage gate rejects
# every measured suite score.
KERNELAGENT_OPTIMIZATION_TARGET = "backward"

# Explicit operator family: the keyword scan in ``_semantic_type`` is a
# first-match over the reference body, so a family whose reference calls
# ``torch.matmul``/``softmax`` internally would be misclassified and the
# family-coverage gate would under-count distinct operators.
KERNELAGENT_OPERATOR_FAMILY = "gelu_backward"

ROWS = 512
HIDDEN = 4096


def gelu_backward(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reference: ``dx = dy * (Phi(x) + x * phi(x))``."""
    cdf = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    return dy * (cdf + x * pdf)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return gelu_backward(dy, x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    dy = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    x = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    return [dy, x]