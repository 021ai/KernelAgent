"""E1-6 baseline problem, family ``convolution`` (KernelBench-style contract).

Task
----
2-D cross-correlation (the deep-learning "convolution") with a square kernel,
unit stride, no padding and no bias:

    out[n, co, oh, ow] = sum_{ci, kh, kw}
        x[n, ci, oh + kh, ow + kw] * w[co, ci, kh, kw]

for float32 ``x: (N, C, H, W)`` and ``w: (C_OUT, C, KH, KW)`` on the target
device.  This is the convolution family representative: it is the classic
im2col + GEMM shape, so a kernel can either materialise the im2col buffer or
fuse the gather into the GEMM inner loop.

Scope
-----
Forward only, float32, NCHW contiguous, stride 1, padding 0, dilation 1, no
bias, no groups, no autocast.  Shapes are kept small (``H=W=64``) so the
im2col buffer stays modest and one candidate fits the verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "convolution"

BATCH = 8
CHANNELS = 32
HEIGHT = 64
WIDTH = 64
OUT_CHANNELS = 64
KERNEL = 3


def convolution(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference: valid 2-D cross-correlation via ``unfold`` + matmul."""
    patches = x.unfold(2, KERNEL, 1).unfold(3, KERNEL, 1)
    # (N, C, OH, OW, KH, KW) -> (N, OH, OW, C * KH * KW)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
        x.shape[0], HEIGHT - KERNEL + 1, WIDTH - KERNEL + 1, -1
    )
    # (C_OUT, C * KH * KW) -> (C * KH * KW, C_OUT)
    flat_weight = weight.reshape(OUT_CHANNELS, -1).transpose(0, 1)
    out = torch.matmul(patches, flat_weight)
    # (N, OH, OW, C_OUT) -> (N, C_OUT, OH, OW)
    return out.permute(0, 3, 1, 2).contiguous()


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return convolution(x, weight)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(BATCH, CHANNELS, HEIGHT, WIDTH, dtype=torch.float32),
        torch.randn(
            OUT_CHANNELS, CHANNELS, KERNEL, KERNEL, dtype=torch.float32
        ),
    ]