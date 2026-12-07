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

# ===================== matadd with persistent programming style ==================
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
    NUM_SMS: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    num_tiles = num_pid_m * num_pid_n

    # iterate over the program id with a stride of the total number of blocks
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS):
        pid_m = tile_id // num_pid_n
        pid_n = tile_id % num_pid_n

        rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        columns = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offsets = rows[:, None] * stride_m + columns[None, :] * stride_n
        valid = (rows[:, None] < M) & (columns[None, :] < N)
        left = tl.load(x_ptr + offsets, mask=valid, other=0.0)
        right = tl.load(y_ptr + offsets, mask=valid, other=0.0)
        tl.store(output_ptr + offsets, left + right, mask=valid)



def add(x: torch.Tensor, y: torch.Tensor):
    M, N = x.shape
    output = torch.empty((M, N), device=x.device, dtype=torch.float16)

    # Get the number of streaming multiprocessors and use it to launch a fixed number of blocks
    device_api = getattr(torch, x.device.type)
    num_multiprocessors = device_api.get_device_properties(x.device).multi_processor_count

    tile_count = triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N)
    grid = (min(num_multiprocessors, tile_count),)
    add_kernel[grid](
        x,
        y,
        output,
        M,
        N,
        x.stride(0),
        x.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        NUM_SMS=num_multiprocessors,
    )
    return output
