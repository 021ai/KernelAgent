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

"""Model registry and configuration for ZJlabAgent."""

import os
from hashlib import sha256
from threading import RLock
from typing import Type

from . import available_models
from .base import BaseProvider
from .model_config import ModelConfig

_provider_instances: dict[type[BaseProvider], tuple[bytes, BaseProvider]] = {}
_provider_lock = RLock()
_PROXY_ENVIRONMENT = (
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
)


def _reset_providers_after_fork() -> None:
    global _provider_lock
    _provider_lock = RLock()
    _provider_instances.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_providers_after_fork)


def _client_fingerprint(provider_class: type[BaseProvider]) -> bytes:
    settings = (*provider_class.client_environment, *_PROXY_ENVIRONMENT)
    values = tuple(os.environ.get(key) for key in settings)
    return sha256(repr(values).encode("utf-8")).digest()


def _get_or_create_provider(provider_class: type[BaseProvider]) -> BaseProvider:
    """Reuse a client only while its construction settings match."""
    with _provider_lock:
        entry = _provider_instances.get(provider_class)
        if entry is not None and entry[0] == _client_fingerprint(provider_class):
            return entry[1]

        provider = provider_class()
        # SDK initialization can apply the configured proxy to the environment.
        _provider_instances[provider_class] = (_client_fingerprint(provider_class), provider)
        return provider


def get_available_models() -> list[ModelConfig]:
    """Return the configured catalog in display and selection order."""
    return available_models.AVAILABLE_MODELS


def _get_model_name_to_config() -> dict[str, ModelConfig]:
    """Index the current model catalog for both routing and console choices."""
    return {model.name: model for model in get_available_models()}


def _resolve_model_config(model_name: str) -> ModelConfig:
    config = _get_model_name_to_config().get(model_name)
    if config is not None:
        return config

    from .openai_provider import OpenAIProvider
    from .relay_provider import RelayProvider

    return ModelConfig(model_name, [OpenAIProvider, RelayProvider])


def get_model_provider(
    model_name: str, preferred_provider: Type[BaseProvider] | None = None
) -> BaseProvider:
    """Return the first available configured provider for the model."""
    candidates = _resolve_model_config(model_name).ordered_providers(preferred_provider)

    for candidate in candidates:
        if (instance := _get_or_create_provider(candidate)).is_available():
            return instance

    tried_names = [provider.__name__ for provider in candidates]
    raise ValueError(
        f"No available provider for model '{model_name}'. "
        f"Tried providers: {tried_names}. "
        f"Check API keys and dependencies."
    )


def is_model_available(
    model_name: str, preferred_provider: Type[BaseProvider] | None = None
) -> bool:
    """Check whether the model can be routed to a ready provider."""
    try:
        get_model_provider(model_name, preferred_provider)
    except Exception:
        return False
    return True
