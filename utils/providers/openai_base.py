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

"""Base provider for OpenAI-compatible APIs."""

import logging
import os
from typing import Any
from .base import ChatMessages, LLMResponse, ProfiledProvider, sample_independently
from .sdk_client import SDKProvider
from .openai_wire import (
    GPT_62_SOL as GPT_62_SOL,
    OPENAI_REASONING_EFFORTS as OPENAI_REASONING_EFFORTS,
    chat_parameters,
    normalize_reasoning_effort as normalize_reasoning_effort,
    responses_parameters,
)
from .env_config import configure_proxy_environment
from ..token_ledger import record as _record_tokens

try:
    from openai import OpenAI

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None


class OpenAICompatibleProvider(SDKProvider):
    """Base provider for OpenAI-compatible APIs."""

    native_completions = True
    client_environment = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_TIMEOUT_S", "OPENAI_MAX_RETRIES")

    def __init__(self, api_key_env: str, base_url: str | None = None):
        self.base_url = base_url
        super().__init__(api_key_env=api_key_env)

    def _sdk_dependencies(self):
        factory = OpenAI if OPENAI_AVAILABLE else None
        return factory, configure_proxy_environment

    def _client_options(self, key: str) -> dict[str, Any]:
        # Long generations use the configured timeout and default to one attempt.
        options: dict[str, Any] = {
            **super()._client_options(key),
            "timeout": float(os.getenv("OPENAI_TIMEOUT_S", "4800")),
            "max_retries": int(os.getenv("OPENAI_MAX_RETRIES", "0")),
        }
        if self.base_url:
            options["base_url"] = self.base_url
        return options

    def _uses_responses_api(self) -> bool:
        return os.getenv("OPENAI_WIRE_API", "chat_completions").lower() == "responses"

    @staticmethod
    def _usage_dict(response: Any) -> dict[str, Any] | None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        if hasattr(usage, "model_dump"):
            return usage.model_dump()
        if hasattr(usage, "dict"):
            return usage.dict()
        return usage if isinstance(usage, dict) else None

    def _build_responses_params(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> dict[str, Any]:
        return responses_parameters(model_name, messages, self, kwargs)

    def _get_responses_response(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> LLMResponse:
        response = self.client.responses.create(
            **self._build_responses_params(model_name, messages, **kwargs)
        )
        logging.getLogger(__name__).info(
            "OpenAI Responses response: id=%s model=%s",
            getattr(response, "id", None),
            getattr(response, "model", model_name),
        )
        usage = self._record_usage(response)
        return LLMResponse(
            content=getattr(response, "output_text", "") or "",
            model=getattr(response, "model", model_name),
            provider=self.name,
            usage=usage,
            response_id=getattr(response, "id", None),
        )

    def _record_usage(self, response: Any) -> dict[str, Any] | None:
        usage = self._usage_dict(response)
        _record_tokens(usage)
        return usage

    def _check_client(self) -> None:
        if not self.is_available():
            raise RuntimeError(f"{self.name} client not available")

    def _chat_reply(
        self, model: str, messages: ChatMessages, options: dict[str, Any],
        *, batch: bool,
    ) -> tuple[Any, dict[str, Any] | None]:
        response = self.client.chat.completions.create(
            **self._build_api_params(model, messages, **options)
        )
        logging.getLogger(__name__).info(
            "OpenAI chat response (%s): %s", "multi" if batch else "single",
            getattr(response, "model_dump", lambda: str(response))(),
        )
        return response, self._record_usage(response)

    def get_response(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> LLMResponse:
        self._check_client()
        if self._uses_responses_api():
            return self._get_responses_response(model_name, messages, **kwargs)

        response, usage = self._chat_reply(model_name, messages, kwargs, batch=False)
        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content,
            model=model_name,
            provider=self.name,
            usage=usage,
            response_id=getattr(response, "id", None),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    def get_multiple_responses(
        self, model_name: str, messages: ChatMessages, n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        self._check_client()
        if self._uses_responses_api():
            return sample_independently(self._get_responses_response, model_name, messages, n, kwargs)

        response, usage = self._chat_reply(model_name, messages, {"n": n, **kwargs}, batch=True)
        return [
            LLMResponse(content=choice.message.content, model=model_name, provider=self.name, usage=usage)
            for choice in response.choices
        ]

    def _build_api_params(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> dict[str, Any]:
        return chat_parameters(model_name, messages, self, kwargs)


class EnvironmentOpenAIProvider(ProfiledProvider, OpenAICompatibleProvider):
    """Read the shared SDK endpoint and the provider's credential configuration."""

    def __init__(self) -> None:
        super().__init__(
            api_key_env=self.profile.api_key_variable,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
