# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# kernel.py
# Triton-based MaxPool3d implementation specialized to the test configuration:
# - Input tensor shape: (N=16, C=32, D=128, H=128, W=128)
# - Pooling params typically called by the test: kernel_size=3, stride=2, padding=1, dilation=3
#
# Notes on fusion:
# - MaxPool3d is a standalone reduction operator. There is no natural upstream/downstream op specified
#   in the test to fuse with (e.g., bias, activation), so this kernel focuses on an efficient single-pass
#   pooling implementation. If a pipeline included additional pointwise ops on the pooled output, those
#   could be fused into the epilogue to reduce memory traffic.

import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool3d_kernel(
    x_ptr,  # *const T
    y_ptr,  # *T
    N,
    C,
    D,
    H,
    W,  # input sizes
    OD,
    OH,
    OW,  # output sizes
    strideN,
    strideC,
    strideD,
    strideH,
    strideW,  # input strides (in elements)
    ostrideN,
    ostrideC,
    ostrideD,
    ostrideH,
    ostrideW,  # output strides (in elements)
    KERNEL_SIZE: tl.constexpr,  # pool kernel size (assumed cubic here)
    STRIDE: tl.constexpr,  # pool stride (assumed same across dims)
    PADDING: tl.constexpr,  # pool padding (assumed same across dims)
    DILATION: tl.constexpr,  # dilation (assumed same across dims)
    BLOCK_W: tl.constexpr,  # vectorized span of OW per program
):
    # Program ids:
    # axis 0: blocks along OW
    # axis 1: specific OD index
    # axis 2: flattened (N*C*OH)
    pid_w = tl.program_id(axis=0)
    pid_d = tl.program_id(axis=1)
    pid_z = tl.program_id(axis=2)

    # Decode pid_z into (n, c, oh)
    oh = pid_z % OH
    nc = pid_z // OH
    c = nc % C
    n = nc // C

    # Compute OW offsets this program handles
    ow_start = pid_w * BLOCK_W
    ow_offsets = ow_start + tl.arange(0, BLOCK_W)
    ow_mask = ow_offsets < OW

    # Output indices along D and H (scalars per program)
    od = pid_d

    # Base starts in input space for the pooling window
    d_base = od * STRIDE - PADDING
    h_base = oh * STRIDE - PADDING
    # Vector of base W inputs for this block
    w_base = ow_offsets * STRIDE - PADDING

    # Accumulator in fp32 for numerical robustness (stores max across the 3x3x3 window)
    acc = tl.full([BLOCK_W], -float("inf"), dtype=tl.float32)

    input_channel = x_ptr + n * strideN + c * strideC

    # Flatten the static D/H/W window while keeping the original visit order.
    for tap in tl.static_range(KERNEL_SIZE ** 3):
        kd = tap // (KERNEL_SIZE * KERNEL_SIZE)
        kh = (tap // KERNEL_SIZE) % KERNEL_SIZE
        kw = tap % KERNEL_SIZE
        depth = d_base + kd * DILATION
        height = h_base + kh * DILATION
        width = w_base + kw * DILATION
        valid_depth = (depth >= 0) & (depth < D)
        valid_height = (height >= 0) & (height < H)
        valid = ow_mask & (width >= 0) & (width < W) & valid_depth & valid_height
        offsets = (
            tl.where(valid_depth, depth, 0) * strideD
            + tl.where(valid_height, height, 0) * strideH
            + tl.where(valid, width, 0) * strideW
        )
        values = tl.load(input_channel + offsets, mask=valid, other=-float("inf"))
        acc = tl.maximum(acc, values.to(tl.float32))

    # Store result
    out_base = y_ptr + n * ostrideN + c * ostrideC + od * ostrideD + oh * ostrideH
    out_ptrs = out_base + ow_offsets * ostrideW
    tl.store(out_ptrs, acc, mask=ow_mask)


def _pool_output_shape(
    input_shape: tuple[int, ...], kernel: int, stride: int, padding: int, dilation: int,
) -> tuple[int, ...]:
    window = dilation * (kernel - 1) + 1
    return tuple((size + 2 * padding - window) // stride + 1 for size in input_shape)


def kernel_function(
    x: torch.Tensor, kernel_size: int, stride: int, padding: int, dilation: int,
):
    """Launch cubic 3D max pooling on one CUDA NCDHW input."""
    if not x.is_cuda:
        raise ValueError("Input must be a CUDA tensor.")
    if x.ndim != 5:
        raise ValueError(
            f"Expected 5D input (N, C, D, H, W), got shape {tuple(x.shape)}"
        )
    if not all(isinstance(value, int) for value in (kernel_size, stride, padding, dilation)):
        raise TypeError("kernel_size, stride, padding, dilation must be ints.")

    batches, channels = x.shape[:2]
    spatial = _pool_output_shape(tuple(x.shape[2:]), kernel_size, stride, padding, dilation)
    out_depth, out_height, out_width = spatial
    if min(spatial) <= 0:
        raise ValueError("Computed non-positive output dimension(s). Check pooling parameters.")

    output = torch.empty((batches, channels, *spatial), device=x.device, dtype=x.dtype)
    width_tile = 64
    grid = (triton.cdiv(out_width, width_tile), out_depth, batches * channels * out_height)
    _maxpool3d_kernel[grid](
        x, output, *x.shape, *spatial, *x.stride(), *output.stride(),
        KERNEL_SIZE=kernel_size, STRIDE=stride, PADDING=padding, DILATION=dilation,
        BLOCK_W=width_tile, num_warps=4, num_stages=2,
    )
    return output
