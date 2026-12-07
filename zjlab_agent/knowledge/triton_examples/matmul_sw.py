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

# ==================== matmul with PID swizzling =================================
import torch
import triton
import triton.language as tl

BLOCK_SIZE_M = 128
BLOCK_SIZE_N = 128
BLOCK_SIZE_K = 128
GROUP_SIZE_M = 8


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    columns = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    reduction = tl.arange(0, BLOCK_SIZE_K)
    lhs = a_ptr + (rows[:, None] % M) * stride_am + reduction[None, :] * stride_ak
    rhs = b_ptr + reduction[:, None] * stride_bk + (columns[None, :] % N) * stride_bn

    total = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_SIZE_K)):
        valid_k = reduction < K - tile * BLOCK_SIZE_K
        a = tl.load(lhs, mask=valid_k[None, :], other=0.0)
        b = tl.load(rhs, mask=valid_k[:, None], other=0.0)
        total = tl.dot(a, b, total)
        lhs += BLOCK_SIZE_K * stride_ak
        rhs += BLOCK_SIZE_K * stride_bk

    destination = c_ptr + rows[:, None] * stride_cm + columns[None, :] * stride_cn
    valid = (rows[:, None] < M) & (columns[None, :] < N)
    tl.store(destination, total.to(tl.float16), mask=valid)


def matmul(a, b):
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    rows, depth = a.shape
    columns = b.shape[1]
    output = torch.empty((rows, columns), dtype=torch.float16, device=a.device)
    row_tiles = triton.cdiv(rows, BLOCK_SIZE_M)
    column_tiles = triton.cdiv(columns, BLOCK_SIZE_N)
    grid = (row_tiles * column_tiles,)
    matmul_kernel[grid](
        a, b, output, rows, columns, depth, *a.stride(), *b.stride(), *output.stride(),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
    )
    return output
