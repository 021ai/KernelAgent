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

"""Element-wise addition example for ZJlabAgent."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from zjlab_agent.cli.example_runner import run_triton_example


def main():
    problem_description = """
Write a Triton kernel for element-wise addition of two vectors:

import torch

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, a, b):
        # Element-wise addition: c = a + b
        return a + b

# Define input dimensions and parameters
vector_size = 1024
dtype = torch.float32

def get_inputs():
    # Generate two random vectors for addition
    a = torch.randn(vector_size, dtype=dtype, device='cuda')
    b = torch.randn(vector_size, dtype=dtype, device='cuda')
    return [a, b]

def get_init_inputs():
    return []
    """

    run_triton_example(
        problem_description,
        title='Element-wise Addition Kernel Generation',
        details=(
            'Vector size: 1024 elements',
            'Operation: C = A + B (element-wise)',
        ),
        label='Element-wise addition',
        output_file=Path('element_add_kernel.py'),
    )


if __name__ == "__main__":
    main()
