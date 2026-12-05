"""E1-6 baseline problem, family ``avg_pool`` (KernelBench-style contract).

Task
----
2-D average pooling with a square window, stride equal to the window size and
no padding:

    out[n, c, oh, ow] = mean_{kh, kw} x[n, c, oh * S + kh, ow * S + kw]

for a float32 ``x: (N, C, H, W)`` on the target device.  This is the avg_pool
family representative: it is memory bound like ``pooling`` but the reduction
is a sum plus a constant divide, so a kernel can accumulate in a vectorised
window and fold the divide into the store.  Eager PyTorch runs a separate
divide pass.

Scope
-----
Forward only, float32, NCHW contiguous, average pooling, stride == window, no
padding, no dilation, no ``ceil_mode``, ``count_include_pad`` irrelevant (no
padding), no autocast.  Shapes are kept small (``H=W=256``) so one candidate
fits the verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "avg_pool"

BATCH = 16
CHANNELS = 64
HEIGHT = 256
WIDTH = 256
WINDOW = 2
STRIDE = 2


def avg_pool(x: torch.Tensor) -> torch.Tensor:
    """Reference: non-overlapping 2-D average pooling."""
    return torch.nn.functional.avg_pool2d(x, kernel_size=WINDOW, stride=STRIDE)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(BATCH, CHANNELS, HEIGHT, WIDTH, dtype=torch.float32)]