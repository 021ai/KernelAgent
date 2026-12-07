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

"""Lookup and CLI choices for the device and compiler configuration tables."""

from collections.abc import Mapping
from typing import TypeVar

Config = TypeVar("Config")


class ConfigOptions:
    @staticmethod
    def names(options: Mapping[str, Config]) -> list[str]:
        return sorted(options)

    @classmethod
    def require(
        cls, options: Mapping[str, Config], name: str, *, label: str, display_name: str,
    ) -> Config:
        try:
            return options[name]
        except KeyError:
            available = ", ".join(cls.names(options))
            raise ValueError(f"Unknown {label} {display_name}. Available: {available}") from None
