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

# ======== matadd with on-host Tensor Memory Accelerator (TMA) integration ==========
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

BLOCK_SIZE_M = 128
BLOCK_SIZE_N = 128


@triton.jit
def add_kernel(
    x_desc,
    y_desc,
    output_desc,
    M,
    N,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    columns = tl.cdiv(N, BLOCK_SIZE_N)
    row_start = (pid // columns) * BLOCK_SIZE_M
    column_start = (pid % columns) * BLOCK_SIZE_N

    left = x_desc.load([row_start, column_start])
    right = y_desc.load([row_start, column_start])
    output_desc.store([row_start, column_start], left + right)


def add(x: torch.Tensor, y: torch.Tensor):
    M, N = x.shape
    output = torch.empty((M, N), device=x.device, dtype=torch.float16)

    tile = [BLOCK_SIZE_M, BLOCK_SIZE_N]
    x_desc, y_desc, output_desc = (
        TensorDescriptor(tensor, tensor.shape, tensor.stride(), tile.copy())
        for tensor in (x, y, output)
    )

    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)
    add_kernel[grid](
        x_desc,
        y_desc,
        output_desc,
        M,
        N,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
    )
    return output
