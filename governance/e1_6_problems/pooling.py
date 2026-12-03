"""E1-6 baseline problem, family ``pooling`` (KernelBench-style contract).

Task
----
2-D max pooling with a square window, stride equal to the window size and no
padding:

    out[n, c, oh, ow] = max_{kh, kw} x[n, c, oh * S + kh, ow * S + kw]

for a float32 ``x: (N, C, H, W)`` on the target device.  This is the pooling
family representative: it is purely memory bound with a strided read pattern,
so a kernel can vectorise the window reduction and avoid the per-window
launch overhead that eager PyTorch pays.

Scope
-----
Forward only, float32, NCHW contiguous, max pooling, stride == window, no
padding, no dilation, no ceil_mode, no autocast.  Shapes are kept small
(``H=W=256``) so one candidate fits the verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "pooling"

BATCH = 16
CHANNELS = 64
HEIGHT = 256
WIDTH = 256
WINDOW = 2


def pooling(x: torch.Tensor) -> torch.Tensor:
    """Reference: non-overlapping 2-D max pooling."""
    return torch.nn.functional.max_pool2d(x, kernel_size=WINDOW, stride=WINDOW)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pooling(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(BATCH, CHANNELS, HEIGHT, WIDTH, dtype=torch.float32)]