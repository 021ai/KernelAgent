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

"""Model configuration dataclass for ZJlabAgent."""

from dataclasses import dataclass
from typing import Type

from .base import BaseProvider


@dataclass
class ModelConfig:
    """Configuration for a specific model."""

    name: str
    provider_classes: list[Type[BaseProvider]]
    description: str = ""

    def ordered_providers(
        self, preferred: Type[BaseProvider] | None = None
    ) -> list[Type[BaseProvider]]:
        """Apply a preferred provider while keeping configured fallback order."""
        if preferred is None:
            return self.provider_classes
        if preferred in self.provider_classes:
            return [preferred]
        allowed = [provider.__name__ for provider in self.provider_classes]
        raise ValueError(
            f"Preferred provider '{preferred.__name__}' "
            f"is not configured for model '{self.name}'. "
            f"Allowed providers: {allowed}"
        )
