# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read the attributed references for optimization techniques."""

import json
from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType


@lru_cache(maxsize=1)
def technique_texts() -> Mapping[str, str]:
    resource = files("zjlab_agent") / "resources" / "optimization_techniques.json"
    payload = json.loads(resource.read_text(encoding="utf-8"))
    return MappingProxyType(payload["techniques"])


def technique_text(key: str) -> str:
    return technique_texts()[key]
