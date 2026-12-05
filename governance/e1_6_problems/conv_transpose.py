"""E1-6 baseline problem, family ``conv_transpose`` (KernelBench-style contract).

Task
----
2-D transposed convolution (the gradient of a stride-2 convolution) with a
square kernel, stride equal to the kernel size, no padding and no bias:

    out[n, co, ih * S + kh, iw * S + kw] += x[n, ci, ih, iw] * w[ci, co, kh, kw]

for float32 ``x: (N, C, H, W)`` and ``w: (C, C_OUT, KH, KW)`` on the target
device.  This is the conv_transpose family representative: the output is
larger than the input and the writes are scattered, so eager PyTorch
materialises a zero-initialised output and then accumulates.  A kernel can
scatter directly and skip the zero-fill pass.

Scope
-----
Forward only, float32, NCHW contiguous, stride == kernel size (so the windows
never overlap and the scatter is race-free), padding 0, dilation 1, no bias,
no groups, no autocast.  Shapes are kept small (``H=W=32``) so the output
stays modest and one candidate fits the verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "conv_transpose"

BATCH = 8
CHANNELS = 32
HEIGHT = 32
WIDTH = 32
OUT_CHANNELS = 64
KERNEL = 2
STRIDE = 2


def conv_transpose(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reference: stride-2 transposed convolution, no bias."""
    return torch.nn.functional.conv_transpose2d(
        x, w, bias=None, stride=STRIDE, padding=0
    )


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return conv_transpose(x, w)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(BATCH, CHANNELS, HEIGHT, WIDTH, dtype=torch.float32),
        torch.randn(CHANNELS, OUT_CHANNELS, KERNEL, KERNEL, dtype=torch.float32),
    ]