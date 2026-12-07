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
"""Apply the generated-code compatibility repairs used by fusion."""

import re

from zjlab_agent.targets.devices import PlatformConfig


_SCALAR_BROADCAST = re.compile(r"tl\.broadcast\(([01])(?:\.0|,)")


def repair_triton_source(code: str, platform: PlatformConfig) -> tuple[str, bool]:
    patched = _SCALAR_BROADCAST.sub(r"\1.0", code)
    if platform.cuda_hacks_to_strip:
        kept = []
        skip_block = False
        for line in patched.split("\n"):
            if skip_block:
                skip_block = bool(line.strip())
            elif any(marker in line for marker in platform.cuda_hacks_to_strip):
                skip_block = "def _fake_torch_device" in line
            else:
                kept.append(line)
        patched = "\n".join(kept)
    return patched, patched != code
