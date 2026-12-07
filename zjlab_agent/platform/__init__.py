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

"""Optimization interfaces, backend implementations and their registry."""

from .component_catalog import exported_implementations as _exported_implementations
from .interfaces import (
    AcceleratorSpecsProvider,
    BottleneckAnalyzerBase,
    KernelBenchmarker,
    KernelProfilerBase,
    KernelVerifier,
    RAGPrescriberBase,
    RooflineAnalyzerBase,
    RooflineResult,
    WorkerRunner,
)
from .registry import PlatformRegistry, registry


_IMPLEMENTATIONS = _exported_implementations()
__all__ = [
    "KernelVerifier",
    "KernelBenchmarker",
    "WorkerRunner",
    "AcceleratorSpecsProvider",
    "KernelProfilerBase",
    "RooflineAnalyzerBase",
    "RooflineResult",
    "BottleneckAnalyzerBase",
    "RAGPrescriberBase",
    *_IMPLEMENTATIONS,
    "PlatformRegistry",
    "registry",
]


def __getattr__(name: str):
    location = _IMPLEMENTATIONS.get(name)
    if location is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    implementation = location.load()
    globals()[name] = implementation
    return implementation


def __dir__() -> list[str]:
    return sorted(globals().keys() | _IMPLEMENTATIONS.keys())
