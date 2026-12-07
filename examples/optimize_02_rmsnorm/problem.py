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


FEATURE_AXIS = 1
DEFAULT_EPSILON = 1e-5


class NormalizationSettings(NamedTuple):
    features: int
    epsilon: float = DEFAULT_EPSILON

    def model_args(self) -> list[int]:
        return [self.features]


class Model(nn.Module):
    """
    Simple model that performs RMS Normalization.
    """

    def __init__(self, num_features: int, eps: float = DEFAULT_EPSILON) -> None:
        """
        Initializes the RMSNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            eps (float, optional): A small value added to the denominator to avoid division by zero. Defaults to 1e-5.
        """
        super().__init__()
        settings = NormalizationSettings(num_features, eps)
        self.num_features, self.eps = settings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies RMS Normalization to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with RMS Normalization applied, same shape as input.
        """
        mean_square = x.square().mean(dim=FEATURE_AXIS, keepdim=True)
        return torch.div(x, (mean_square + self.eps).sqrt())


# Keep the original benchmark shape by default while allowing profiling and
# live demos to use a smaller tensor without editing this problem file.
batch_size = int(os.getenv("RMSNORM_BATCH_SIZE", "112"))
features = int(os.getenv("RMSNORM_FEATURES", "64"))
dim1 = int(os.getenv("RMSNORM_DIM1", "512"))
dim2 = int(os.getenv("RMSNORM_DIM2", "512"))


def _input_shape() -> tuple[int, int, int, int]:
    return batch_size, features, dim1, dim2


def get_inputs() -> list[torch.Tensor]:
    return [torch.rand(_input_shape())]


def get_init_inputs() -> list[int]:
    return NormalizationSettings(_input_shape()[FEATURE_AXIS]).model_args()
