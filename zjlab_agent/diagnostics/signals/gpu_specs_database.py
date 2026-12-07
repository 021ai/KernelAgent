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

"""Read the attributed NVIDIA specifications shipped with the package."""

import json
from importlib.resources import files
from types import MappingProxyType


def _load_device_specs() -> dict[str, dict[str, object]]:
    catalog = files("zjlab_agent") / "resources" / "nvidia_device_specs.json"
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    return {
        name: {"name": name, **fields}
        for name, fields in payload["devices"].items()
    }


GPU_SPECS_DATABASE = MappingProxyType(_load_device_specs())
