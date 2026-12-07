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


"""Read the launch parameters from the first explicit Triton configuration."""

import re


_CONFIG = re.compile(r"triton\.Config\s*\(\s*\{([^}]*)\}(?:\s*,\s*([^)]*))?\)")
_BLOCK = re.compile(r"""['"](\w+)['"]\s*:\s*(\d+)""")
_LAUNCH = re.compile(r"(\w+)\s*=\s*(\d+)")


def extract_triton_config(kernel_code: str) -> dict[str, int]:
    match = _CONFIG.search(kernel_code)
    if match is None:
        return {}
    blocks, launch = match.groups()
    return {
        name: int(value)
        for pattern, section in ((_BLOCK, blocks), (_LAUNCH, launch or ""))
        for name, value in pattern.findall(section)
    }
