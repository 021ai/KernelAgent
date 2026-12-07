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


SpatialSize = int | tuple[int, int, int]


class PoolingWindow(NamedTuple):
    """Spatial arguments shared by the benchmark and its PyTorch reference."""

    kernel_size: SpatialSize
    stride: SpatialSize | None
    padding: SpatialSize
    dilation: SpatialSize


class Model(nn.Module):
    """
    Simple model that performs Max Pooling 3D.
    """

    def __init__(
        self,
        kernel_size: SpatialSize,
        stride: SpatialSize | None = None,
        padding: SpatialSize = 0,
        dilation: SpatialSize = 1,
        return_indices: bool = False,
        ceil_mode: bool = False,
    ) -> None:
        """
        Initializes the Max Pooling 3D layer.

        Args:
            kernel_size (int): Size of the kernel for the max pooling operation.
            stride (int, optional): Stride of the pooling operation. Defaults to None, which means stride is equal to kernel_size.
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
            dilation (int, optional): Spacing between kernel elements. Defaults to 1.
            return_indices (bool, optional): Whether to return indices of the maximum values. Defaults to False.
            ceil_mode (bool, optional): When True, the output size is ceil(input_size / stride) instead of floor. Defaults to False.
        """
        super().__init__()
        window = PoolingWindow(kernel_size, stride, padding, dilation)
        self.maxpool = nn.MaxPool3d(*window, return_indices=return_indices, ceil_mode=ceil_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Applies Max Pooling 3D to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, dim1, dim2, dim3).

        Returns:
            Pooled tensor, plus argmax indices when requested.
        """
        return self.maxpool(x)


batch_size = int(os.getenv("MAXPOOL_BATCH_SIZE", "16"))
channels = int(os.getenv("MAXPOOL_CHANNELS", "32"))
dim1 = int(os.getenv("MAXPOOL_DEPTH", "128"))
dim2 = int(os.getenv("MAXPOOL_HEIGHT", "128"))
dim3 = int(os.getenv("MAXPOOL_WIDTH", "128"))
kernel_size = 3
stride = 2
padding = 1
dilation = 3


def get_inputs():
    input_shape = (batch_size, channels, dim1, dim2, dim3)
    return [torch.rand(input_shape)]


def get_init_inputs():
    return list(PoolingWindow(kernel_size, stride, padding, dilation))
