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

import torch
import triton
import triton.language as tl


"""
RMS Normalization over the channel/feature dimension (dim=1) for NCHW tensors using Triton.

Fusion and design notes:
- We implement the whole RMSNorm in a single Triton kernel: reduction of sum-of-squares across channels
  and the normalization write-back are fused into one kernel launch. Within the kernel, we do two passes
  over the input per tile: first to accumulate the sum of squares along the feature dimension, second to
  apply the normalization scale and store. This avoids allocating any intermediate tensors while keeping
  the Python wrapper free of compute.
- The kernel is tiled along the contiguous W dimension for coalesced loads/stores, and iterates over C
  (features) to perform the reduction and normalization. Masking is used for boundary conditions.
- The wrapper supports both in-place and out-of-place operation. If no output tensor is provided, we
  default to in-place to reduce peak memory consumption for the large test tensor.

Runtime constraints:
- All math is inside the Triton kernel (tl.load/tl.store/tl.math.rsqrt, etc.).
- The Python wrapper only validates arguments, allocates output (if requested), and launches the kernel.
- No torch.nn / torch.nn.functional usage anywhere in the execution path.
"""


@triton.jit
def _rmsnorm_nchw_kernel(
    x_ptr,
    y_ptr,
    N,
    C,
    H,
    W,
    stride_nx,
    stride_cx,
    stride_hx,
    stride_wx,
    stride_ny,
    stride_cy,
    stride_hy,
    stride_wy,
    eps,
    BLOCK_W: tl.constexpr,
):
    # 2D launch:
    #  - axis 0 tiles along W
    #  - axis 1 enumerates all (N*H) rows
    pid_w = tl.program_id(axis=0)
    pid_nh = tl.program_id(axis=1)

    # Which n and h row are we processing?
    n = pid_nh // H
    h = pid_nh - n * H  # equivalent to pid_nh % H

    # Offsets along W for this tile
    start_w = pid_w * BLOCK_W
    offs_w = start_w + tl.arange(0, BLOCK_W)
    mask_w = offs_w < W

    # Cast strides and indices to int64 for address arithmetic safety
    stride_nx = tl.full([], stride_nx, tl.int64)
    stride_cx = tl.full([], stride_cx, tl.int64)
    stride_hx = tl.full([], stride_hx, tl.int64)
    stride_wx = tl.full([], stride_wx, tl.int64)
    stride_ny = tl.full([], stride_ny, tl.int64)
    stride_cy = tl.full([], stride_cy, tl.int64)
    stride_hy = tl.full([], stride_hy, tl.int64)
    stride_wy = tl.full([], stride_wy, tl.int64)

    n = n.to(tl.int64)
    h = h.to(tl.int64)
    offs_w_i64 = offs_w.to(tl.int64)

    # Build the per-lane addresses once and reuse them for both channel passes.
    input_row = x_ptr + (n * stride_nx + h * stride_hx + offs_w_i64 * stride_wx)
    output_row = y_ptr + (n * stride_ny + h * stride_hy + offs_w_i64 * stride_wy)

    # Accumulator for sum of squares across channels (compute in float32)
    acc = tl.zeros([BLOCK_W], dtype=tl.float32)

    # First pass: accumulate sum of squares along C
    # Use a dynamic loop since C is provided at runtime.
    for c in tl.range(0, C):
        channel = c.to(tl.int64)
        values = tl.load(input_row + channel * stride_cx, mask=mask_w, other=0.0).to(tl.float32)
        acc += values * values

    # Compute inverse RMS: inv_rms = 1 / sqrt(mean(x^2) + eps)
    # mean is acc / C
    c_f32 = tl.full([1], C, dtype=tl.float32)
    mean = acc / c_f32
    inv_rms = tl.math.rsqrt(mean + eps)

    # Second pass: normalize and store
    for c in tl.range(0, C):
        channel = c.to(tl.int64)
        values = tl.load(input_row + channel * stride_cx, mask=mask_w, other=0.0)
        normalized = (values.to(tl.float32) * inv_rms).to(values.dtype)
        tl.store(output_row + channel * stride_cy, normalized, mask=mask_w)


def _parse_kernel_args(x, args, kwargs):
    """Resolve epsilon, the optional channel check, and the first supplied output alias."""
    epsilon = kwargs.pop("eps", None)
    features = kwargs.pop("num_features", None)
    if features is None:
        features = kwargs.pop("features", None)

    output = None
    for name in ("out", "output", "y", "dst"):
        output = kwargs.pop(name, None)
        if output is not None:
            break

    if len(args) == 1:
        value, = args
        if features is None and isinstance(value, int):
            features = int(value)
        elif epsilon is None:
            epsilon = float(value)
    elif len(args) == 2:
        first, second = args
        if isinstance(first, int):
            if features is None:
                features = int(first)
            if epsilon is None:
                epsilon = float(second)
        else:
            if epsilon is None:
                epsilon = float(first)
            if features is None and isinstance(second, int):
                features = int(second)

    return 1e-5 if epsilon is None else epsilon, features, output


def _launch_rmsnorm(source: torch.Tensor, destination: torch.Tensor, epsilon: float) -> None:
    batch, channels, height, width = source.shape
    block_width = 256
    grid = (triton.cdiv(width, block_width), batch * height)
    _rmsnorm_nchw_kernel[grid](
        source,
        destination,
        batch,
        channels,
        height,
        width,
        *source.stride(),
        *destination.stride(),
        float(epsilon),
        BLOCK_W=block_width,
        num_warps=4,
        num_stages=2,
    )


def kernel_function(x, *args, **kwargs):
    """
    RMS Normalization over feature/channel dim (dim=1) for NCHW tensors on MUSA.

    Behavior:
    - Normalizes each (n, h, w) vector across channels c in [0, C), computing:
        rms = sqrt(mean(x[n, :, h, w]^2) + eps)
        y[n, c, h, w] = x[n, c, h, w] / rms
    - Uses a single fused Triton kernel launch with a two-pass streaming strategy:
        1) Reduce sum of squares across C
        2) Apply scale and write normalized values
      This avoids Python-side compute and keeps memory usage low (no large intermediates).
    - If an output tensor is provided via out/output/y/dst, writes there. Otherwise, performs in-place
      normalization on x to minimize peak memory.

    Accepted call patterns (examples):
      - kernel_function(x)
      - kernel_function(x, eps)
      - kernel_function(x, features)
      - kernel_function(x, eps, features)
      - kernel_function(x, num_features=..., eps=...)
      - kernel_function(x, out=prealloc), kernel_function(x, output=...), y=..., dst=...

    Args:
      x: MUSA tensor with shape (N, C, H, W). Dtype: float16 or bfloat16 recommended.
      eps: small epsilon for numerical stability (default 1e-5)
      num_features: expected C; if provided, validated against x.shape[1]
      out/output/y/dst: optional output tensor. If omitted, operation runs in-place on x.

    Returns:
      The normalized tensor (same shape/type/device as x). If run in-place and returning None is
      acceptable to the caller, you may still return x for convenience.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.device.type != "musa":
        raise ValueError("x must be on a MUSA device")
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            f"Unsupported dtype: {x.dtype}. Use float16, bfloat16, or float32."
        )

    eps, num_features, out = _parse_kernel_args(x, args, kwargs)

    channels = x.shape[1]
    if num_features is not None and int(num_features) != channels:
        raise ValueError(
            f"num_features ({num_features}) does not match input channels ({channels})."
        )

    # Setup output tensor. If not provided, do in-place to save memory (huge tensors in the test).
    if out is None:
        # In-place: write results directly to x
        y = x
    else:
        if not isinstance(out, torch.Tensor):
            raise TypeError("Provided output must be a torch.Tensor")
        if out.shape != x.shape or out.device != x.device or out.dtype != x.dtype:
            raise ValueError(
                "Output tensor must match input in shape, device, and dtype."
            )
        y = out

    _launch_rmsnorm(x, y, eps)
    return y
