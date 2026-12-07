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
# Matrix-vector multiplication using Triton: C = A @ B
# Implements the exact problem from the test:
#   - M = 2048
#   - K = 1,048,576
#   - A: (M, K), BF16
#   - B: (K, 1), BF16
#   - C: (M, 1), BF16
#
# Notes on fusion:
# - The entire operation (matrix-vector product) is executed in a single Triton kernel.
# - There is nothing else to fuse (no bias/activation in the test), so no extra kernel stages are required.
# - All math is performed inside the Triton kernel; the Python wrapper only validates/allocates/configures.
#
# Triton programming guidelines followed:
# - Use @triton.jit for kernels.
# - Use tl.constexpr for compile-time constants (BLOCK_M, BLOCK_K).
# - Proper indexing with tl.program_id, tl.arange, and tl.cdiv.
# - Use tl.load/tl.store with masks for OOB protection and coalesced access on contiguous inputs.
# - Accumulate in FP32 for numerical stability and convert to BF16 on store.

import triton
import triton.language as tl
import torch


@triton.jit
def _matvec_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Program id along the M dimension (each program computes a block of rows)
    pid_m = tl.program_id(0)

    # Row indices this program handles
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # Help compiler with alignment information
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    row_base = a_ptr + offs_m[:, None] * stride_am
    destination = c_ptr + offs_m * stride_cm
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Iterate over K dimension in chunks of BLOCK_K
    # Use tl.range to ensure proper device-side looping
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # Also assist compiler with alignment info for K offsets
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

        left_offsets = row_base + offs_k[None, :] * stride_ak
        right_offsets = b_ptr + offs_k * stride_bk
        valid = m_mask[:, None] & k_mask[None, :]
        a = tl.load(left_offsets, mask=valid, other=0).to(tl.float32)
        b = tl.load(right_offsets, mask=k_mask, other=0).to(tl.float32)

        # Fused multiply-accumulate for rows in this tile:
        # sum over K tile dimension for each row
        acc += tl.sum(a * b[None, :], axis=1)

    tl.store(destination, acc.to(tl.bfloat16), mask=m_mask)


def _column_view(vector: torch.Tensor, reduction_size: int) -> torch.Tensor:
    shape = tuple(vector.shape)
    if vector.ndim == 1:
        if shape != (reduction_size,):
            raise ValueError(
                f"When B is 1D, expected shape [K]={reduction_size}, but got {shape}"
            )
        return vector.view(reduction_size, 1)
    if vector.ndim == 2:
        if shape != (reduction_size, 1):
            raise ValueError(f"B must be [K, 1], got {shape} (K must match A.shape[1])")
        return vector
    raise ValueError("B must be 1D [K] or 2D [K, 1].")


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Launch the BF16 CUDA matrix-vector kernel with a column or flat vector."""
    if not (A.is_cuda and B.is_cuda):
        raise ValueError("A and B must be CUDA tensors.")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError("A and B must be torch.bfloat16 tensors.")
    if A.ndim != 2:
        raise ValueError("A must be 2D [M, K].")

    rows, width = A.shape
    column = _column_view(B, width)
    output = torch.empty((rows, 1), device=A.device, dtype=A.dtype)
    row_tile, reduction_tile = 128, 256
    grid = (triton.cdiv(rows, row_tile),)
    _matvec_kernel[grid](
        A, column, output, rows, width,
        *A.stride(), *column.stride(), *output.stride(),
        BLOCK_M=row_tile, BLOCK_K=reduction_tile, num_warps=4, num_stages=2,
    )
    return output
