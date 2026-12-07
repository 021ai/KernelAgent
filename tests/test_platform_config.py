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

"""Tests for PlatformConfig module."""

import os
from importlib import import_module
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zjlab_agent.platform_config import (
    DEFAULT_PLATFORM,
    PLATFORMS,
    get_platform,
    get_platform_choices,
)


@pytest.mark.parametrize(
    ("legacy", "implementation"),
    [
        ("backend_registry", "backends"),
        ("platform_config", "devices"),
        ("torch_platform", "torch_runtime"),
        ("config_options", "options"),
    ],
)
def test_legacy_target_imports_share_module_state(legacy, implementation):
    assert import_module(f"zjlab_agent.{legacy}") is import_module(
        f"zjlab_agent.targets.{implementation}"
    )


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        ("optimization.components.searching.history.models", "optimization.search.archive.models"),
        ("optimization.components.searching.strategy.beam_search", "optimization.search.policies.beam_search"),
        ("optimization.components.searching.sampling.sampler", "optimization.search.legacy.sampling.sampler"),
        ("optimization.components.searching.mutation.mutator", "optimization.search.legacy.mutation.mutator"),
        ("optimization.components.benchmarking.device_events", "measurement.benchmark.device_events"),
        ("optimization.components.profiling.ncu_wrapper_factory", "measurement.ncu.ncu_wrapper_factory"),
        ("performance.roofline.ncu_roofline", "diagnostics.roofline.ncu_roofline"),
        ("performance.database.code_samples", "knowledge.triton_examples"),
    ],
)
def test_relocated_workflow_imports_share_implementations(legacy, canonical):
    assert import_module(f"zjlab_agent.{legacy}") is import_module(f"zjlab_agent.{canonical}")


def test_cuda_device_discovery_preserves_order_and_falls_back(monkeypatch):
    from zjlab_agent.platform import device_visibility

    query = Mock(return_value=SimpleNamespace(stdout="5\n2\n"))
    monkeypatch.setattr(device_visibility.subprocess, "run", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 3,1, ")
    assert device_visibility.cuda_device_ids() == [3, 1]
    query.assert_not_called()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-uuid")
    assert device_visibility.cuda_device_ids() == [5, 2]
    query.return_value.stdout = "invalid"
    assert device_visibility.cuda_device_ids() == [0]
    query.side_effect = FileNotFoundError
    assert device_visibility.cuda_device_ids() == [0]


def test_platform_choices_and_default_follow_registry():
    choices = get_platform_choices()
    assert choices == sorted(PLATFORMS)
    assert {"cuda", "musa", "xpu"} <= set(choices)
    assert DEFAULT_PLATFORM == "cuda"
    assert get_platform(DEFAULT_PLATFORM).name == DEFAULT_PLATFORM


@pytest.mark.parametrize("platform_name", get_platform_choices())
def test_platform_config_preserves_device_contract(platform_name):
    config = get_platform(platform_name)
    assert config is PLATFORMS[platform_name]
    assert config.name == config.device_string == config.torch_namespace == platform_name
    assert isinstance(config.guidance_block, str)
    assert isinstance(config.kernel_guidance, str)
    assert isinstance(config.cuda_hacks_to_strip, tuple)


@pytest.mark.parametrize("platform_name", ["cuda", "musa", "xpu"])
def test_platform_guidance_matches_device_requirements(platform_name):
    config = get_platform(platform_name)
    if platform_name == "cuda":
        assert config.guidance_block == config.kernel_guidance == ""
        assert config.cuda_hacks_to_strip == ()
    else:
        assert platform_name in config.guidance_block.lower()
        assert "cuda" in config.guidance_block.lower()
        assert config.kernel_guidance
        assert config.cuda_hacks_to_strip


@pytest.mark.parametrize("name", ["invalid_platform", "nonexistent", "CUDA", "Xpu", "", "   ", " cuda ", None])
def test_platform_lookup_rejects_invalid_names_and_lists_choices(name):
    with pytest.raises(ValueError) as exc_info:
        get_platform(name)
    message = str(exc_info.value)
    assert f"Unknown platform '{name}'" in message
    assert all(choice in message for choice in get_platform_choices())


def test_registry_loads_registrations_in_order_and_preserves_overrides():
    from zjlab_agent.platform.registry import PlatformRegistry

    registry = PlatformRegistry([
        ("verifier", "fixture", lambda: "prior"),
        ("benchmarker", "fixture", lambda: "measure"),
        ("verifier", "fixture", lambda: "latest"),
    ])
    assert registry.list_components() == ["benchmarker", "verifier"]
    assert registry.create("verifier", "fixture") == "latest"
    assert not registry.has("unregistered", "fixture")
    assert registry.list_implementations("unregistered") == []
    assert registry.list_components() == ["benchmarker", "verifier"]


def test_worker_components_keep_explicit_override_without_building_other_factory(monkeypatch):
    from importlib import import_module
    from zjlab_agent.optimization.candidate_evaluation import OptimizationWorker

    platform_registry = import_module("zjlab_agent.platform.registry")
    registry = platform_registry.PlatformRegistry()

    def should_not_construct():
        raise AssertionError("replaced factory was called")

    registry.register("profiler", "configured", should_not_construct)
    registry.register("roofline_analyzer", "configured", lambda gpu_name: [gpu_name])
    monkeypatch.setattr(platform_registry, "registry", registry)

    worker = OptimizationWorker.__new__(OptimizationWorker)
    supplied = object()
    worker._platform = {"profiler": supplied}
    worker._platform_config = {"profiler": "configured", "roofline_analyzer": "configured"}
    worker.logger = worker.log_dir = worker.artifact_dir = worker.ncu_bin_path = None
    worker.profiling_semaphore = worker.openai_model = worker.roofline_config = None
    worker.gpu_name = "fixture GPU"
    worker.num_bottlenecks_to_request = 1

    worker._resolve_platform_config()
    assert worker._platform == {"profiler": supplied, "roofline_analyzer": ["fixture GPU"]}

if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_platform_import_and_registry_listing_defer_backend_loading():
    import subprocess
    import sys

    script = """
import sys
import zjlab_agent.platform as platform

prefix = 'zjlab_agent.platform.'
families = ('nvidia', 'musa', 'noop')
assert not any(prefix + family in sys.modules for family in families)
assert platform.registry.list_implementations('specs_provider') == ['musa', 'noop', 'nvidia']
assert 'NvidiaVerifier' in dir(platform) and 'NoOpVerifier' in platform.__all__
assert not any(prefix + family in sys.modules for family in families)
instance = platform.registry.create('specs_provider', 'musa', unused=True)
assert type(instance).__name__ == 'MusaAcceleratorSpecsProvider'
assert prefix + 'musa' in sys.modules
assert prefix + 'nvidia' not in sys.modules
from zjlab_agent.platform import NvidiaVerifier
from zjlab_agent.platform.nvidia import NvidiaVerifier as implementation
assert NvidiaVerifier is implementation
assert prefix + 'noop' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
