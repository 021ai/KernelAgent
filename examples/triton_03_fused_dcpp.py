#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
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

"""Fused dot-compress operation example for ZJlabAgent."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from zjlab_agent.cli.example_runner import run_triton_example


def main():
    problem_description = """
Write a Triton kernel for fused dot-compress operation:

# NOTE: You should only write ONE kernel to do the entire operation, instead of writing multiple kernels

import torch

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        # Fused dot-compress operation
        # Step 1: Compute X^T @ Y (batch matrix multiplication)
        xty = torch.bmm(x.permute(0, 2, 1), y)
        
        # Step 2: Add Z and multiply with X
        out = torch.bmm(x, xty + z)
        
        return out

# Define input dimensions and parameters

B=2048
NUM_EMB, DIM, NUM_COMPRESS_EMB = 512, 128, 32

def generate_dot_compress_inputs(
    B: int,  # batch size
    NUM_EMB: int,  # num embeddings
    DIM: int,  # embedding dimension
    NUM_COMPRESS_EMB: int,  # num compressed embeddings
    dtype: torch.dtype = torch.float16,  # dtype of the inputs
    requires_grad: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    x = torch.randn(
        (B, NUM_EMB, DIM),
        device="cuda",
        dtype=dtype,
    ).requires_grad_(requires_grad)
    y = torch.randn(
        (B, NUM_EMB, NUM_COMPRESS_EMB),
        device="cuda",
        dtype=dtype,
    ).requires_grad_(requires_grad)
    z = torch.randn(
        (B, DIM, NUM_COMPRESS_EMB),
        device="cuda",
        dtype=dtype,
    ).requires_grad_(requires_grad)

    return x, y, z


def get_init_inputs():
    return []
    """

    run_triton_example(
        problem_description,
        title='Fused Dot-Compress Operation Kernel Generation',
        details=(
            'Batch size: 8, Matrix dimensions: 128x64',
            'Operation: X^T @ Y, then X @ (X^T @ Y + Z)',
        ),
        label='Fused dot-compress',
        output_file=Path('fused_dcpp_kernel.py'),
    )


if __name__ == "__main__":
    main()
