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

"""Read top-level JSON values embedded in model output."""

import json
import re
from collections.abc import Iterator
from typing import Any


_CONTAINER = re.compile(r"[\[{]")


def json_containers(text: str) -> Iterator[dict[str, Any] | list[Any]]:
    decoder = json.JSONDecoder()
    offset = 0
    while start := _CONTAINER.search(text, offset):
        try:
            value, offset = decoder.raw_decode(text, start.start())
        except json.JSONDecodeError:
            offset = start.end()
            continue
        yield value
