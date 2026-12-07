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

# ======== matmul with on-host Tensor Memory Accelerator (TMA) integration ==========
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

BLOCK_SIZE_M = 128
BLOCK_SIZE_N = 128
BLOCK_SIZE_K = 128


@triton.jit
def matmul_kernel(
    a_desc,
    b_desc,
    c_desc,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    columns = tl.cdiv(N, BLOCK_SIZE_N)
    row_start = (pid // columns) * BLOCK_SIZE_M
    column_start = (pid % columns) * BLOCK_SIZE_N

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        reduction_start = k * BLOCK_SIZE_K
        a = a_desc.load([row_start, reduction_start])
        b = b_desc.load([reduction_start, column_start])
        accumulator = tl.dot(a, b, accumulator)
    c_desc.store([row_start, column_start], accumulator.to(tl.float16))


def matmul(a, b):
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    tiles = ([BLOCK_SIZE_M, BLOCK_SIZE_K], [BLOCK_SIZE_K, BLOCK_SIZE_N], [BLOCK_SIZE_M, BLOCK_SIZE_N])
    a_desc, b_desc, c_desc = (
        TensorDescriptor(tensor, tensor.shape, tensor.stride(), tile)
        for tensor, tile in zip((a, b, c), tiles)
    )

    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)
    matmul_kernel[grid](
        a_desc,
        b_desc,
        c_desc,
        M,
        N,
        K,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )
    return c
