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

"""Device discovery that leaves accelerator runtimes uninitialized."""

import os
import subprocess
from collections.abc import Iterable


def _numeric_device_ids(entries: Iterable[str]) -> list[int]:
    try:
        return [int(entry) for entry in entries if entry.strip()]
    except ValueError:
        return []


def cuda_device_ids() -> list[int]:
    """Resolve physical CUDA indices before worker processes are started."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if ids := _numeric_device_ids(visible.split(",")):
        return ids

    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return [0]
    return _numeric_device_ids(query.stdout.splitlines()) or [0]
