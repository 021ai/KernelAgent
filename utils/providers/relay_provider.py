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

"""Translate requests and replies for the configured model relay."""

import logging
import os
from threading import Lock
from time import monotonic
from typing import Any

import requests

from .base import ChatMessages, DEFAULT_COMPLETION_TOKENS, BaseProvider, LLMResponse, ProfiledProvider, ProviderProfile


_REQUEST_DEFAULTS = {"temperature": 0.7, "max_tokens": DEFAULT_COMPLETION_TOKENS, "top_p": 1.0}
_PROBE_RETRY_S = 5


def _request_payload(
    model: str, messages: ChatMessages, options: dict[str, Any], *, sample_count: int,
) -> dict[str, Any]:
    payload = {
        "messages": messages,
        "model": model,
        **{key: options.get(key, value) for key, value in _REQUEST_DEFAULTS.items()},
        "n": sample_count,
    }
    if options.get("high_reasoning_effort"):
        payload["reasoning"] = {"effort": "high"}
    payload.update({key: options[key] for key in ("text", "reasoning") if key in options})
    return payload


def _trace_exchange(title: str, payload: Any, label: str) -> None:
    logging.debug("\n=== DEBUG: %s ===", title)
    logging.debug(payload)
    logging.debug("=== END %s ===\n", label)


class RelayProvider(ProfiledProvider, BaseProvider):
    """Forward model calls to a configurable Plugboard-compatible server."""

    profile = ProviderProfile("relay", "Relay")
    native_completions = True

    client_environment = ("LLM_RELAY_URL",)

    def __init__(self):
        self.server_url = os.getenv("LLM_RELAY_URL", "http://127.0.0.1:11434")
        self.is_available_flag = False
        self._next_probe_at = 0.0
        self._probe_lock = Lock()
        super().__init__()

    def _initialize_client(self) -> None:
        try:
            requests.get(f"{self.server_url}/", timeout=5)
        except Exception:
            self.is_available_flag = False
            self._next_probe_at = monotonic() + _PROBE_RETRY_S
        else:
            self.is_available_flag = True

    def _send_request(self, payload: dict[str, Any]) -> list[LLMResponse]:
        _trace_exchange("PROMPT SENT TO LLM RELAY", payload, "PROMPT")
        reply = requests.post(
            self.server_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=int(os.getenv("LLM_RELAY_TIMEOUT_S", "600")),
        )
        if reply.status_code != 200:
            raise RuntimeError(f"Server returned status {reply.status_code}: {reply.text}")
        items = reply.json()
        _trace_exchange("RAW LLM RELAY RESPONSE", items, "RESPONSE")
        return self._decode_replies(payload["model"], items)

    def _decode_replies(self, model: str, items: Any) -> list[LLMResponse]:
        if not isinstance(items, list) or any(not isinstance(row, dict) for row in items):
            raise ValueError("Model relay response must be an array of reply objects")
        return [
            LLMResponse(
                content=row.get("output", ""),
                model=model,
                provider=self.name,
                response_id=row.get("plugboard_request_id"),
            )
            for row in items
        ]

    def get_response(
        self, model_name: str, messages: ChatMessages, **kwargs
    ) -> LLMResponse:
        replies = self.get_multiple_responses(model_name, messages, **kwargs)
        if not replies:
            raise RuntimeError("Model relay returned no replies")
        return replies[0]

    def get_multiple_responses(
        self, model_name: str, messages: ChatMessages, n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        payload = _request_payload(model_name, messages, kwargs, sample_count=n)
        return self._send_request(payload)

    def is_available(self) -> bool:
        if not self.is_available_flag and monotonic() >= self._next_probe_at:
            with self._probe_lock:
                if not self.is_available_flag and monotonic() >= self._next_probe_at:
                    self._initialize_client()
        return self.is_available_flag
