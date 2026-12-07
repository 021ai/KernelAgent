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

import os

from typing import NamedTuple

import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs matrix-vector multiplication (C = A * B).
    """

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix-vector multiplication.

        Args:
            A: Input matrix of shape (M, K).
            B: Input vector of shape (K, 1).

        Returns:
            Output vector of shape (M, 1).
        """
        if A.ndim == B.ndim == 2:
            return torch.mm(A, B)
        return torch.matmul(A, B)


M = int(os.getenv("MATVEC_M", "2048"))
K = int(os.getenv("MATVEC_K", "1048576"))


class MatVecWorkload(NamedTuple):
    matrix: tuple[int, int]
    column: tuple[int, int]
    model_args: tuple[()] = ()


def _workload() -> MatVecWorkload:
    return MatVecWorkload((M, K), (K, 1))


def get_inputs():
    workload = _workload()
    return [torch.rand(workload.matrix), torch.rand(workload.column)]


def get_init_inputs():
    return list(_workload().model_args)
