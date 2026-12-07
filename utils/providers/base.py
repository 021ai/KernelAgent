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

"""Base provider interface for LLM providers."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, NoReturn
import os


DEFAULT_COMPLETION_TOKENS = 8192
ChatMessages = list[dict[str, str]]


@dataclass
class LLMResponse:
    """Standardized response from LLM providers."""

    content: str
    model: str
    provider: str
    usage: dict[str, Any] | None = None
    response_id: str | None = None
    # Fix 6-1: 'length' lets callers detect output-cap truncation with zero
    # config on well-behaved servers. None means "unknown" (not "stop"), so
    # construction sites that do not surface it simply fall back to the
    # token-threshold detection without any behavior hole.
    finish_reason: str | None = None


def resolve_output_cap(
    model_name: str, provider: "BaseProvider | None" = None, default: int = 16384
) -> int:
    """Effective output-token cap for requests to ``model_name`` (fix 6-1).

    Priority:
      1. ``KERNELAGENT_OUTPUT_CAP`` env override (deployment assertion; the
         zero-code path when switching to a model the registry does not know);
      2. the per-model registry (``provider.get_max_tokens_limit``);
      3. ``default`` (offline/test environments where no provider exists).

    The web clamp in ``OpenAICompatibleProvider`` consumes this same resolver
    so the requested limit and the truncation-detection threshold never
    disagree.
    """
    override = os.getenv("KERNELAGENT_OUTPUT_CAP")
    if override and override.strip().isdigit() and int(override) > 0:
        return int(override)
    if provider is not None:
        try:
            cap = int(provider.get_max_tokens_limit(model_name))
        except Exception:
            cap = 0
        if cap > 0:
            return cap
    return default


def _environment_key(env_var: str) -> str | None:
    value = os.getenv(env_var)
    return None if value in (None, "", "your-api-key-here") else value


def sample_independently(
    request: Callable[..., LLMResponse],
    model: str,
    messages: ChatMessages,
    count: int,
    options: Mapping[str, Any] | Callable[[int], Mapping[str, Any]],
) -> list[LLMResponse]:
    """Issue independent requests with fixed or per-sample options."""
    indices = range(count)
    if callable(options):
        variants = map(options, indices)
    else:
        variants = (options for _ in indices)
    return [request(model, messages, **settings) for settings in variants]


def _unimplemented_provider(provider: object, operation: str) -> NoReturn:
    raise NotImplementedError(f"{type(provider).__name__} must implement {operation}()")


class BaseProvider(ABC):
    """Base class for all LLM providers."""

    client_environment: ClassVar[tuple[str, ...]] = ()
    native_completions: ClassVar[bool] = False
    default_completion_tokens: ClassVar[int] = DEFAULT_COMPLETION_TOKENS

    _get_api_key = staticmethod(_environment_key)

    def __init__(self) -> None:
        self.client: Any = None
        connection = self._initialize_client()
        if connection is not None:
            self.client = connection

    @abstractmethod
    def _initialize_client(self) -> Any:
        """Return a client, or initialize gateway state and return None."""
        _unimplemented_provider(self, "_initialize_client")

    @abstractmethod
    def get_response(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> LLMResponse:
        """
        Get response from the LLM provider.

        Args:
            model_name: Name of the model to use
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional parameters (temperature, max_tokens, etc.)

        Returns:
            LLMResponse with standardized format
        """
        _unimplemented_provider(self, "get_response")

    def get_multiple_responses(
        self, model_name: str, messages: ChatMessages, n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        """
        Get multiple responses from the LLM provider.

        Args:
            model_name: Name of the model to use
            messages: List of message dicts with 'role' and 'content'
            n: Number of responses to generate
            **kwargs: Additional parameters

        Returns:
            List of LLMResponse objects
        """
        return sample_independently(self.get_response, model_name, messages, n, kwargs)

    def is_available(self) -> bool:
        """Report whether the default client lifecycle produced a usable client."""
        return self.client is not None

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier used in response records."""
        raise NotImplementedError("A provider must declare its response identifier")

    def supports_multiple_completions(self) -> bool:
        """Whether this provider supports native multiple completions (n > 1)."""
        return self.native_completions

    def get_max_tokens_limit(self, model_name: str) -> int:
        """Get the maximum tokens limit for a model."""
        return getattr(self, "default_completion_tokens", DEFAULT_COMPLETION_TOKENS)



@dataclass(frozen=True)
class ProviderProfile:
    name: str
    label: str
    api_key_variable: str = ""


class ProfiledProvider:
    """Give built-in providers a single name and credential description."""

    profile: ClassVar[ProviderProfile]

    @property
    def name(self) -> str:
        return self.profile.name
