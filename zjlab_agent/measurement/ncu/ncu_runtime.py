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

"""Options shared by the NVIDIA profiling adapter and NCU command launcher."""

from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from zjlab_agent.measurement.ncu.kernel_profiler import KernelProfiler

DEFAULT_NCU_TIMEOUT_SECONDS = 300


@dataclass(eq=False, repr=False)
class NcuRuntime:
    ncu_bin_path: str | None = None
    ncu_timeout_seconds: int = DEFAULT_NCU_TIMEOUT_SECONDS
    profiling_semaphore: Any | None = None

    def command_options(self) -> dict[str, Any]:
        return {
            "ncu_bin": self.ncu_bin_path,
            "timeout": self.ncu_timeout_seconds,
            "launch_skip": 3,
            "launch_count": 20,
        }


def create_ncu_profiler(
    *, logger: Logger, artifacts_dir: Path, logs_dir: Path, runtime: NcuRuntime,
) -> "KernelProfiler":
    """Prepare the workspace and construct an NCU profiler when first needed."""
    from zjlab_agent.measurement.ncu.kernel_profiler import KernelProfiler

    profiler = KernelProfiler(
        logger=logger,
        artifacts_dir=artifacts_dir,
        logs_dir=logs_dir,
        ncu_bin_path=runtime.ncu_bin_path,
        ncu_timeout_seconds=runtime.ncu_timeout_seconds,
        profiling_semaphore=runtime.profiling_semaphore,
    )
    profiler.prepare_artifacts()
    return profiler
