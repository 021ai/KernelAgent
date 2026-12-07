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

"""OpenAI provider implementation."""

from .base import ProviderProfile
from .openai_base import GPT_62_SOL, EnvironmentOpenAIProvider


class OpenAIProvider(EnvironmentOpenAIProvider):
    """OpenAI API provider."""

    profile = ProviderProfile("openai", "OpenAI", "OPENAI_API_KEY")

    def get_max_tokens_limit(self, model_name: str) -> int:
        """Get the output-token limit used by ZJlabAgent requests."""
        lowered = model_name.lower()
        if any(family in lowered for family in ("deepseek", "musacoder")):
            # Keep enough room for reasoning or a complete native kernel bundle.
            return 32768
        if model_name == GPT_62_SOL or model_name.startswith("gpt-5.6"):
            return 128000
        if model_name.startswith(("gpt-5", "gpt-4", "o3", "o1")):
            return 32000
        if model_name.startswith("gpt-3.5"):
            return 16000
        return super().get_max_tokens_limit(model_name)
