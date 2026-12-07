#!/usr/bin/env python3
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

"""Prepare console model and provider choices without starting provider clients."""

from __future__ import annotations

from collections.abc import Iterable

from utils.providers import AnthropicProvider, BaseProvider, GrokProvider, OpenAIProvider, RelayProvider
from utils.providers.model_config import ModelConfig

_PROFILES = {
    provider.__name__: provider.profile
    for provider in (OpenAIProvider, AnthropicProvider, GrokProvider, RelayProvider)
}
_COMPACT_LABELS = {"claude-sonnet-4-5-20250929": "Claude Sonnet 4.5"}


class ModelCatalog:
    def __init__(self, models: Iterable[ModelConfig]):
        self._models = tuple(models)
        self._by_model: dict[str, tuple[type[BaseProvider], ...]] = {}
        self._providers: dict[str, type[BaseProvider]] = {}
        for model in self._models:
            classes = tuple(model.provider_classes)
            self._by_model[model.name] = classes
            self._providers.update((provider.__name__, provider) for provider in classes)

    def models(self, *, descriptions: bool = False) -> list[tuple[str, str]]:
        return [
            (_COMPACT_LABELS.get(model.name, model.description) if descriptions else model.name, model.name)
            for model in self._models
        ]

    def providers(self, model: str) -> list[tuple[str, str]]:
        return [
            (provider_display_name(provider), provider.__name__)
            for provider in self._by_model.get(model, ())
        ]

    def grouped_by_provider(self) -> dict[type[BaseProvider], list[ModelConfig]]:
        groups: dict[type[BaseProvider], list[ModelConfig]] = {}
        for model in self._models:
            for provider in model.provider_classes:
                groups.setdefault(provider, []).append(model)
        return groups

    def provider(self, name: str) -> type[BaseProvider]:
        return self._providers[name]


def provider_display_name(provider: type[BaseProvider]) -> str:
    profile = provider.__dict__.get("profile")
    return provider().name if profile is None else profile.name


def provider_key_variable(name: str) -> str:
    profile = _PROFILES.get(name)
    return "" if profile is None else profile.api_key_variable


def provider_label(name: str) -> str:
    profile = _PROFILES.get(name)
    return name if profile is None else profile.label


def provider_dropdown_update(
    catalog: ModelCatalog, model: str | None, *, missing_value: str | None = None,
    clear_missing_model: bool = True,
) -> dict:
    if not model and not clear_missing_model:
        return {}
    choices = catalog.providers(model) if model else []
    return {"choices": choices, "value": choices[0][1] if choices else missing_value}


def credential_input_update(provider: str | None) -> dict[str, str]:
    if not provider:
        return {}
    variable = provider_key_variable(provider)
    if variable:
        label, prefix = ("Anthropic", "sk-ant-") if variable == "ANTHROPIC_API_KEY" else ("OpenAI", "sk-")
        return dict(
            label=f"🔑 {label} API Key (Optional)",
            placeholder=f"{prefix}... (or set {variable})",
            info=f"Used only for this session. You can also set {variable} in your environment or .env.",
        )
    return dict(
        label="🔑 API Key (Not required for Relay)",
        placeholder="Relay provider uses local server; no key required.",
        info="Relay models use a local relay server. Ensure it's running; no API key needed.",
    )


def model_key_variable(model: str) -> str:
    model = model.lower()
    return "ANTHROPIC_API_KEY" if "claude" in model or "anthropic" in model else "OPENAI_API_KEY"
