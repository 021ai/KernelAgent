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

"""Utility script to list all available models and their providers."""

import os
import sys
from collections.abc import Iterator

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from utils.providers import get_available_models, is_model_available
from zjlab_agent.cli.model_selection import ModelCatalog, provider_display_name

# Load environment variables
load_dotenv()


def model_inventory_lines(catalog: ModelCatalog) -> Iterator[str]:
    rule = "=" * 80
    yield rule
    yield "ZJlabAgent - Available Models"
    yield rule
    for provider, models in catalog.grouped_by_provider().items():
        yield f"\n🔹 {provider_display_name(provider).upper()} Provider:"
        yield "-" * 50
        for model in models:
            status = "✅ Available" if is_model_available(model.name, provider) else "❌ Not Available"
            yield f"  {model.name:<35} {status}"
            if model.description:
                yield f"    └─ {model.description}"

    yield "\n" + rule
    yield "Usage:"
    yield "Set OPENAI_MODEL in .env file to any available model name."
    yield "Example: OPENAI_MODEL=gpt-5"
    yield rule


def main() -> None:
    for line in model_inventory_lines(ModelCatalog(get_available_models())):
        print(line)


if __name__ == "__main__":
    main()
