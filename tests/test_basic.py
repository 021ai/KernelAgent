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


from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("export", "source_module"),
    [
        ("KernelGenerationAgent", "generation.kernel_generation"),
        ("WorkerManager", "verification.parallel_verification"),
        ("VerificationWorker", "verification.candidate_validation"),
        ("PromptManager", "prompt_manager"),
        ("KernelBackendConfig", "backend_registry"),
        ("KernelBundle", "artifacts.bundles"),
        ("get_kernel_backend", "backend_registry"),
    ],
)
def test_imports(export, source_module):
    package = import_module("zjlab_agent")
    implementation = import_module(f"zjlab_agent.{source_module}")
    assert export in package.__all__
    assert getattr(package, export) is getattr(implementation, export)
