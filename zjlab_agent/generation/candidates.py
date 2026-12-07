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

"""Decode and validate initial native kernel candidates."""

from logging import Logger

from ..artifacts.native_validation import require_musa_wrapper
from zjlab_agent.targets.backends import (
    KernelBackendConfig,
    KernelBundle,
    extract_kernel_bundle,
)
from ..kernel_call_binding import kernel_signature_bindability, runtime_bindability_probe


def extract_musa_seed(
    response: str,
    problem_description: str,
    backend: KernelBackendConfig,
    logger: Logger | None = None,
) -> KernelBundle | None:
    bundle = extract_kernel_bundle(response)
    if bundle is None:
        return None

    wrapper = require_musa_wrapper(bundle, backend)

    # The static check can miss buffers created by model constructors.
    static_error = kernel_signature_bindability(wrapper, problem_description)
    if static_error:
        binding_error = runtime_bindability_probe(
            wrapper, problem_description, static_reason=static_error
        )
        if binding_error is None and logger is not None:
            logger.info(
                "Runtime bindability probe overruled the static "
                "rejection (static names under-approximate model "
                "buffers); accepting the seed"
            )
        if binding_error:
            raise ValueError(binding_error)
    return bundle
