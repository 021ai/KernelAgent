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

"""Built-in role registrations and package exports for optimization backends."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class ComponentLocation:
    module: str
    name: str
    worker_platform: str | None = None

    def load(self) -> Callable[..., Any]:
        return getattr(import_module(f".{self.module}", __package__), self.name)


_COMPONENTS = {
    "verifier": ("NvidiaVerifier", "MusaVerifier", "NoOpVerifier"),
    "benchmarker": ("NvidiaBenchmarker", "MusaBenchmarker", "NoOpBenchmarker"),
    "worker_runner": ("NvidiaWorkerRunner", "MusaWorkerRunner", "NoOpWorkerRunner"),
    "specs_provider": ("NvidiaAcceleratorSpecsProvider", "MusaAcceleratorSpecsProvider", "NoOpSpecsProvider"),
    "profiler": ("NvidiaKernelProfiler", "MusaKernelProfiler", "NoOpProfiler"),
    "roofline_analyzer": ("NvidiaRooflineAnalyzer", "UtilizationRooflineAnalyzer", "NoOpRooflineAnalyzer"),
    "bottleneck_analyzer": ("NvidiaBottleneckAnalyzer", "MusaBottleneckAnalyzer", "NoOpBottleneckAnalyzer"),
    "rag_prescriber": ("NvidiaRAGPrescriber", "OptimizationRAGPrescriber", "NoOpRAGPrescriber"),
}
_FAMILIES = ("nvidia", "musa", "noop")
_SHARED_DIAGNOSTICS = {"roofline_analyzer", "rag_prescriber"}


def built_in_components() -> Iterator[tuple[str, str, ComponentLocation]]:
    for role, names in _COMPONENTS.items():
        for family, name in zip(_FAMILIES, names, strict=True):
            module = "diagnostics" if family == "musa" and role in _SHARED_DIAGNOSTICS else family
            worker_platform = "musa" if role == "worker_runner" and family == "musa" else None
            yield role, family, ComponentLocation(module, name, worker_platform)


def exported_implementations() -> dict[str, ComponentLocation]:
    bindings = tuple(built_in_components())
    return {
        location.name: location
        for exported_family in ("nvidia", "noop")
        for _, family, location in bindings
        if family == exported_family
    }
