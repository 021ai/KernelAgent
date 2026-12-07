#!/usr/bin/env python3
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

"""Fused matrix multiplication with block normalization example."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from zjlab_agent.cli.example_runner import run_triton_example


def main():
    problem_description = """
Write a Triton kernel for fused matrix multiplication with block normalization:

import torch
import torch.nn as nn

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.norm = nn.LayerNorm(32)

    def forward(self, a, b, residual=None, use_residual=False):
        # Matrix multiplication
        x = a @ b
        
        # Optional residual addition
        if use_residual and residual is not None:
            x = x + residual
            
        # Block-wise normalization
        m, n = x.shape
        x = x.reshape(m, -1, 32)  # block_dim = 32
        x = self.norm(x)
        x = x.reshape(m, n)
        return x

# Define input dimensions and parameters
M, K, N = 128, 64, 256
block_dim = 32
dtype = torch.float32

def get_inputs():
    # Generate matrices and optional residual
    a = torch.randn(M, K, dtype=dtype, device='cuda')
    b = torch.randn(K, N, dtype=dtype, device='cuda') 
    residual = torch.randn(M, N, dtype=dtype, device='cuda')
    return [a, b, residual, True]  # use_residual=True

def get_init_inputs():
    return []
    """

    run_triton_example(
        problem_description,
        title='Fused Matrix Multiplication + Block Normalization Kernel Generation',
        details=(
            'Matrix dimensions: A(128, 64) @ B(64, 256)',
            'Block dimension: 32',
            'Operation: Fused matmul + optional residual + block normalization',
        ),
        label='Fused matmul + block norm',
        output_file=Path('fused_reduction_gemm_kernel.py'),
    )


if __name__ == "__main__":
    main()
