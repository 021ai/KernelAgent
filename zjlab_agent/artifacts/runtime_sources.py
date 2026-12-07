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

"""Stage the runtime modules imported by isolated measurement scripts."""

from pathlib import Path
from shutil import copy2


def stage_case_runtime(
    directory: Path, *, include_device_events: bool = False, include_example_check: bool = False,
) -> None:
    from zjlab_agent import case_suite, kernel_call_binding

    sources = [
        (case_suite.__file__, "kernel_case_suite.py"),
        (kernel_call_binding.__file__, "kernel_call_binding.py"),
    ]
    if include_device_events:
        from zjlab_agent.measurement.benchmark import device_events

        sources.append((device_events.__file__, "device_events.py"))
    if include_example_check:
        from zjlab_agent import example_check, model_arguments

        sources.extend([
            (example_check.__file__, "kernel_example_check.py"),
            (model_arguments.__file__, "kernel_model_arguments.py"),
        ])
    for origin, name in sources:
        copy2(origin, directory / name)
