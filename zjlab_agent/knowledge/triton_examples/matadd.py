# Copyright (c) Meta Platforms, Inc. and affiliates.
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

# ============================ unoptimized matadd =================================
import torch
import triton
import triton.language as tl

BLOCK_SIZE_M = 128
BLOCK_SIZE_N = 128


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    M,
    N,
    stride_m,
    stride_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    columns = tl.program_id(0) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    rows = tl.program_id(1) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offsets = rows[:, None] * stride_m + columns[None, :] * stride_n
    valid = (rows[:, None] < M) & (columns[None, :] < N)
    left = tl.load(x_ptr + offsets, mask=valid, other=0.0)
    right = tl.load(y_ptr + offsets, mask=valid, other=0.0)
    tl.store(output_ptr + offsets, left + right, mask=valid)


def add(x: torch.Tensor, y: torch.Tensor):
    rows, columns = x.shape
    result = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    grid = (triton.cdiv(columns, BLOCK_SIZE_N), triton.cdiv(rows, BLOCK_SIZE_M))
    add_kernel[grid](
        x, y, result, *x.shape, *x.stride(),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
    )
    return result
