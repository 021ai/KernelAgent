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

"""Platform component registry.

Maps ``(component_key, implementation_name)`` pairs to factory
callables so that a YAML config like::

    platform:
      verifier: nvidia
      benchmarker: nvidia

can drive component selection at runtime.

Usage::

    from zjlab_agent.platform.registry import registry

    # Resolve a single component
    verifier = registry.create("verifier", "nvidia")

    # Resolve a full config dict (unrecognised kwargs are filtered
    # per-factory so callers can pass a shared kwargs bag)
    components = registry.create_from_config(
        {"verifier": "nvidia", "benchmarker": "nvidia"},
        log_dir=some_path, logger=some_logger, benchmark_lock=lock,
    )

    # Register a new backend
    registry.register("verifier", "rocm", RocmVerifier)
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from .component_catalog import ComponentLocation, built_in_components


Factory = Callable[..., Any]
FactoryEntry = Factory | ComponentLocation
Registration = tuple[str, str, FactoryEntry]


def _default_family(selection: dict[str, str] | str | None) -> str | None:
    if selection is None or isinstance(selection, str):
        return selection or "nvidia"
    return None


class PlatformRegistry:
    """Select component factories and pass them their accepted context."""

    def __init__(self, registrations: Iterable[Registration] = ()) -> None:
        self._entries: dict[tuple[str, str], FactoryEntry] = {}
        for role, family, factory in registrations:
            self.register(role, family, factory)

    def register(self, component: str, name: str, factory: FactoryEntry) -> None:
        """Set the factory for a role and implementation name."""
        self._entries[component, name] = factory

    def list_components(self) -> list[str]:
        """Return role names in display order."""
        return sorted({component for component, _ in self._entries})

    def list_implementations(self, component: str) -> list[str]:
        """Return implementation names in display order."""
        return sorted(name for role, name in self._entries if role == component)

    def has(self, component: str, name: str) -> bool:
        return (component, name) in self._entries

    def _factory(self, component: str, name: str) -> Factory:
        entry = self._entries.get((component, name))
        if entry is not None:
            return entry.load() if isinstance(entry, ComponentLocation) else entry
        choices = self.list_implementations(component)
        if choices:
            raise KeyError(f"Unknown implementation {name!r} for {component!r}. Registered: {choices}")
        raise KeyError(f"Unknown component {component!r}. Registered: {self.list_components()}")

    def create(self, component: str, name: str, **kwargs: Any) -> Any:
        factory = self._factory(component, name)
        return factory(**_filter_kwargs(factory, kwargs))

    def expand_selection(self, selection: dict[str, str] | str | None) -> dict[str, str]:
        """Expand a family shorthand to the registered roles."""
        family = _default_family(selection)
        if family is None:
            return dict(selection)
        return dict.fromkeys(self.list_components(), family)

    def worker_platform(self, selection: dict[str, str] | str | None, requested: str) -> str:
        """Resolve the launch target of a registered runner with a fixed platform."""
        family = _default_family(selection)
        if family is None:
            family = dict(selection).get("worker_runner")
        location = self._entries.get(("worker_runner", family)) if family is not None else None
        if isinstance(location, ComponentLocation) and location.worker_platform:
            return location.worker_platform
        return requested

    def create_from_config(self, config: dict[str, str], **kwargs: Any) -> dict[str, Any]:
        """Build components in configuration order from the same context."""
        return self.create_missing(config, {}, kwargs)

    def create_missing(
        self, config: Mapping[str, str], existing: Mapping[str, Any], context: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Construct configured roles for which the caller supplied no component."""
        pending = ((role, implementation) for role, implementation in config.items() if role not in existing)
        return {role: self.create(role, implementation, **context) for role, implementation in pending}



def _filter_kwargs(
    factory: Callable[..., Any],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Return the subset of *kwargs* accepted by *factory*'s signature.

    If the factory accepts ``**kwargs`` (VAR_KEYWORD), all kwargs are
    passed through unfiltered.
    """
    try:
        parameters = inspect.signature(factory).parameters
    except (ValueError, TypeError):
        return kwargs
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return kwargs

    keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return {
        name: value
        for name, value in kwargs.items()
        if name in parameters and parameters[name].kind in keyword_kinds
    }


registry = PlatformRegistry(built_in_components())
