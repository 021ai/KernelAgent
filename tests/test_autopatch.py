#!/usr/bin/env python3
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

"""Exercise backend-specific Triton source repair rules."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zjlab_agent.platform_config import get_platform


_CUDA_AVAILABILITY = "torch.cuda.is_available = lambda: True"
_BACKEND_ENV = 'os.environ["TRITON_BACKENDS"] = "cuda"'
_DEVICE_OVERRIDE = """_real_torch_device = torch.device
def _fake_torch_device(arg):
    return _real_torch_device(arg)
torch.device = _fake_torch_device
"""


@pytest.mark.parametrize(("platform", "source", "removed"), [
    pytest.param("xpu", _CUDA_AVAILABILITY, (_CUDA_AVAILABILITY,), id="xpu_strips_cuda_is_available_hack"),
    pytest.param("musa", _CUDA_AVAILABILITY, (_CUDA_AVAILABILITY,), id="musa_strips_cuda_is_available_hack"),
    pytest.param(
        "xpu", _DEVICE_OVERRIDE, ("def _fake_torch_device", "_real_torch_device"),
        id="xpu_strips_fake_torch_device",
    ),
    pytest.param("xpu", _BACKEND_ENV, ('os.environ["TRITON_BACKENDS"]',), id="xpu_strips_triton_backends_env"),
    pytest.param("cuda", _CUDA_AVAILABILITY, (), id="cuda_platform_does_not_strip_hacks"),
    pytest.param("xpu", "import torch\nx = torch.randn(10, device='xpu')", (), id="xpu_no_change_when_no_hacks_present"),
    pytest.param(
        "xpu", f"{_CUDA_AVAILABILITY}\n{_BACKEND_ENV}\n",
        (_CUDA_AVAILABILITY, 'os.environ["TRITON_BACKENDS"]'), id="xpu_strips_multiple_hacks",
    ),
])
def test_cuda_hack_compatibility(platform, source, removed):
    from zjlab_agent.fusion.triton_repairs import repair_triton_source

    target = get_platform(platform)
    patched, changed = repair_triton_source(source, target)
    assert changed is bool(removed)
    if removed:
        assert all(fragment not in patched for fragment in removed)
    else:
        assert patched == source
    assert repair_triton_source(patched, target) == (patched, False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
