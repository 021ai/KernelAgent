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

"""Lifecycle shared by key-authenticated SDK providers."""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

from .base import BaseProvider


class SDKProvider(BaseProvider):
    api_key_env: str

    _original_proxy_env = None

    def __init__(self, *, api_key_env: str | None = None) -> None:
        if api_key_env is not None:
            self.api_key_env = api_key_env
        super().__init__()

    @abstractmethod
    def _sdk_dependencies(self) -> tuple[Callable[..., Any] | None, Callable[[], Any]]:
        """Return the SDK constructor and proxy configuration callback."""

    def _client_options(self, key: str) -> dict[str, Any]:
        return {"api_key": key}

    def _initialize_client(self) -> Any:
        factory, configure_proxy = self._sdk_dependencies()
        if factory is None:
            return
        key = self._get_api_key(self.api_key_env)
        if key is None:
            return
        self._original_proxy_env = configure_proxy()
        return factory(**self._client_options(key))

    def is_available(self) -> bool:
        factory, _ = self._sdk_dependencies()
        return factory is not None and super().is_available()
