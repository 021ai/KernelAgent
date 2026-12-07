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

"""Provide Anthropic completions for the generation and verification stages."""

from typing import Any

from .base import (
    ChatMessages, DEFAULT_COMPLETION_TOKENS, LLMResponse, ProfiledProvider, ProviderProfile, sample_independently,
)
from .sdk_client import SDKProvider
from .env_config import configure_proxy_environment

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

ANTHROPIC_AVAILABLE = Anthropic is not None


class AnthropicProvider(ProfiledProvider, SDKProvider):
    """Send the existing single-turn prompt through the Anthropic Messages API."""

    profile = ProviderProfile("anthropic", "Anthropic", "ANTHROPIC_API_KEY")

    api_key_env = profile.api_key_variable
    client_environment = (api_key_env,)

    def _sdk_dependencies(self):
        factory = Anthropic if ANTHROPIC_AVAILABLE else None
        return factory, configure_proxy_environment

    def _message_request(
        self, model: str, messages: ChatMessages, options: dict[str, Any],
    ) -> dict[str, Any]:
        limit = self.get_max_tokens_limit(model)
        last_content = messages[-1]["content"] if messages else ""
        return {
            "model": model,
            "messages": [{"role": "user", "content": last_content}],
            "max_tokens": min(options.get("max_tokens", DEFAULT_COMPLETION_TOKENS), limit),
            "temperature": options.get("temperature", 0.7),
        }

    def get_response(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError("Anthropic client not available")
        reply = self.client.messages.create(**self._message_request(model_name, messages, kwargs))
        for block in reply.content:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                return LLMResponse(content=text, model=model_name, provider=self.name)
        raise RuntimeError("Anthropic returned no text content")

    def get_multiple_responses(
        self, model_name: str, messages: ChatMessages, n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        start_temperature = kwargs.get("temperature", 0.7)
        return sample_independently(
            self.get_response, model_name, messages, n,
            lambda index: {"temperature": start_temperature + index * 0.1},
        )
