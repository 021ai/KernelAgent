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

"""Translate OpenAI-compatible request options into wire payloads."""

import os
from typing import Any

from .base import ChatMessages, DEFAULT_COMPLETION_TOKENS, BaseProvider, resolve_output_cap


GPT_62_SOL = "gpt-6.2-sol"
OPENAI_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
_REASONING_EFFORT_ALIASES = {
    "不推理": "none",
    "无": "none",
    "低": "low",
    "中": "medium",
    "中等": "medium",
    "高": "high",
    "极高": "xhigh",
    "最高": "max",
    "最大": "max",
}


def normalize_reasoning_effort(value: Any) -> str | None:
    """Normalize and validate OpenAI reasoning effort configuration."""

    if value is None or value == "":
        return None
    normalized = str(value).strip().lower()
    normalized = _REASONING_EFFORT_ALIASES.get(normalized, normalized)
    if normalized not in OPENAI_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported OpenAI reasoning effort {value!r}. Expected one of: "
            f"{', '.join(OPENAI_REASONING_EFFORTS)}"
        )
    return normalized


def _reasoning_effort(model_name: str, options: dict[str, Any]) -> str | None:
    effort = normalize_reasoning_effort(
        options.get("reasoning_effort") or os.getenv("OPENAI_REASONING_EFFORT")
    )
    if model_name == GPT_62_SOL:
        if effort == "none":
            raise ValueError(f"{GPT_62_SOL} requires reasoning effort of low or higher")
        return effort or "medium"
    return effort


def _output_limit(model: str, provider: BaseProvider, options: dict[str, Any]) -> int:
    return min(options.get("max_tokens", DEFAULT_COMPLETION_TOKENS), resolve_output_cap(model, provider))


def responses_parameters(
    model: str, messages: ChatMessages, provider: BaseProvider, options: dict[str, Any],
) -> dict[str, Any]:
    effort = _reasoning_effort(model, options)
    if effort is None and options.get("high_reasoning_effort"):
        effort = "high"
    payload = {
        "model": model,
        "input": messages,
        "max_output_tokens": _output_limit(model, provider, options),
        "store": False,
    }
    if effort:
        payload["reasoning"] = {"effort": effort}
    return payload


def chat_parameters(
    model: str, messages: ChatMessages, provider: BaseProvider, options: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if "timeout" in options:
        payload["timeout"] = options["timeout"]
    modern = model == GPT_62_SOL or model.startswith(("gpt-5", "o"))
    if not modern:
        payload["temperature"] = options.get("temperature", 0.7)
    budget_key = "max_completion_tokens" if modern else "max_tokens"
    payload[budget_key] = _output_limit(model, provider, options)
    if "n" in options:
        payload["n"] = options["n"]

    effort = _reasoning_effort(model, options)
    if model == GPT_62_SOL:
        payload["reasoning_effort"] = effort
    elif model.startswith(("gpt-5", "grok-")):
        payload["reasoning_effort"] = effort or "high"
    elif model.startswith(("o3", "o1")) and options.get("high_reasoning_effort"):
        payload["reasoning_effort"] = "high"
    return payload
