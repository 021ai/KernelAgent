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

"""Load backend prompt templates and resolve MUSA operator variants."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .context import musa_operator_family
from zjlab_agent.targets.backends import KernelBackendConfig

if TYPE_CHECKING:
    from jinja2 import Environment, Template


def operator_template(stage: str, operator_type: str) -> str:
    family = musa_operator_family(operator_type)
    return f"musa_kernel_{stage}_{family}.j2"


def load_prompt_templates(
    env: Environment,
    directory: Path,
    backend: KernelBackendConfig,
    overrides: Mapping[str, str],
    overridable: Collection[str],
) -> dict[str, Template]:
    defaults = {
        "test_generation": backend.test_generation_template,
        "kernel_generation": backend.generation_template,
        "kernel_refinement": backend.refinement_template,
        "kernel_optimization": backend.optimization_template,
        "triton_guidelines": backend.guidelines_template,
        "reflexion_prompt": "reflexion_prompt.j2",
    }
    templates = {}
    for name, filename in defaults.items():
        override = overrides.get(name) if name in overridable else None
        if override:
            path = Path(override)
            if not path.exists():
                raise FileNotFoundError(f"Template override not found: {path}")
            templates[name] = env.from_string(path.read_text())
        elif (directory / filename).exists():
            templates[name] = env.get_template(filename)
        elif name != "reflexion_prompt":
            raise FileNotFoundError(f"Template file not found: {directory / filename}")
    return templates


class PromptTemplateCatalog:
    """Keep file-backed and runtime templates for one backend and environment."""

    def __init__(
        self,
        env: Environment,
        directory: Path,
        backend: KernelBackendConfig,
        overrides: Mapping[str, str],
        overridable: Collection[str],
    ) -> None:
        self.env = env
        self.directory = directory
        self.backend = backend
        self.overrides = overrides
        self.overridable = overridable
        self.entries = self._read_files()

    def _read_files(self) -> dict[str, Template]:
        return load_prompt_templates(
            self.env, self.directory, self.backend, self.overrides, self.overridable,
        )

    def reload(self) -> None:
        if self.env.cache is not None:
            self.env.cache.clear()
        self.entries = self._read_files()

    def add_source(self, name: str, source: str) -> None:
        compiled = self.env.from_string(source)
        self.entries[name] = compiled

    def lookup(self, name: str, *, checked: bool = False) -> Template:
        try:
            return self.entries[name]
        except KeyError:
            if checked:
                raise ValueError(
                    f"Template '{name}' not found. Available: {list(self.entries)}"
                ) from None
            raise

    def render(self, name: str, variables: Mapping[str, Any], *, checked: bool = False) -> str:
        return self.lookup(name, checked=checked).render(**variables)

    def kernel(self, stage: str, operator_type: str) -> Template:
        name = f"kernel_{stage}"
        if (
            stage != "refinement"
            and self.backend.name == "musa"
            and not self.overrides.get(name)
        ):
            variant = operator_template(stage, operator_type)
            if (self.directory / variant).exists():
                return self.env.get_template(variant)
        return self.entries[name]
