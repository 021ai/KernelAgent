"""E1-6 baseline problem, family ``gelu`` (KernelBench-style contract).

Task
----
Exact (erf-based) GELU activation:

    out = 0.5 * x * (1 + erf(x / sqrt(2)))

for a float32 ``x: (ROWS, HIDDEN)`` on the target device.  This is the gelu
family representative: it is purely memory bound and eager PyTorch launches
several elementwise kernels for one expression, so a single fused kernel can
collapse the whole chain into one read and one write.

Scope
-----
Forward only, float32, contiguous, exact erf form (not the tanh
approximation), no autocast.  The expression is written out explicitly so the
reference and the kernel compare the same formula.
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
KERNELAGENT_OPERATOR_FAMILY = "gelu"

ROWS = 512
HIDDEN = 4096


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Reference: exact erf-based GELU."""
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, HIDDEN, dtype=torch.float32)]