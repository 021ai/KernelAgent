"""E1-6 baseline problem, family ``max_pool`` (KernelBench-style contract).

Task
----
2-D max pooling with a non-overlapping ``WINDOW x WINDOW`` window:
``y[b, c, i, j] = max over the window at (i, j)``.

Scope
-----
``HEIGHT``/``WIDTH`` are multiples of ``WINDOW``, so there is no partial
window and the output shape is exact.  Max (unlike mean) is order-independent,
so the reference and a correct kernel agree bit-for-bit.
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
KERNELAGENT_OPERATOR_FAMILY = "max_pool"

BATCH = 16
CHANNELS = 64
HEIGHT = 256
WIDTH = 256
WINDOW = 2


def max_pool2d(x: torch.Tensor) -> torch.Tensor:
    """Reference: non-overlapping 2-D max pooling."""
    return torch.nn.functional.max_pool2d(x, kernel_size=WINDOW, stride=WINDOW)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool2d(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(BATCH, CHANNELS, HEIGHT, WIDTH, dtype=torch.float32)]