# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Grok provider for third-party OpenAI-compatible endpoints."""

from .base import ProviderProfile
from .openai_base import EnvironmentOpenAIProvider


class GrokProvider(EnvironmentOpenAIProvider):
    """Route Grok through the configured OpenAI-compatible API and credential."""

    profile = ProviderProfile("grok", "Grok", "OPENAI_API_KEY")
    native_completions = False
    default_completion_tokens = 128000
