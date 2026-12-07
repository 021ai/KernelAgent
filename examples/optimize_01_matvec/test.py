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

"""Correctness test for matrix-vector multiplication kernel."""

import sys
from pathlib import Path

from kernel import kernel_function
from problem import Model, get_init_inputs, get_inputs

try:
    from kernel_example_check import verify_example
except ModuleNotFoundError as exc:
    if exc.name != "kernel_example_check":
        raise
    checkout = Path(__file__).resolve().parent.parent.parent
    if (checkout / "zjlab_agent" / "__init__.py").is_file():
        sys.path.insert(0, str(checkout))
    from zjlab_agent.example_check import verify_example


def test_kernel():
    """Check the kernel against the reference with the shared CUDA verifier."""
    return verify_example(Model, get_inputs, get_init_inputs, kernel_function)


if __name__ == "__main__":
    sys.exit(0 if test_kernel() else 1)
