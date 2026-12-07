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

"""NVIDIA (CUDA / NCU) implementations of platform interfaces.

These wrap the existing NVIDIA-specific code that was previously inlined
in ``OptimizationManager``.  When no explicit platform components are
provided, these are used as the default.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from zjlab_agent.measurement.ncu.kernel_profiler import KernelProfiler
from zjlab_agent.measurement.ncu.ncu_runtime import DEFAULT_NCU_TIMEOUT_SECONDS
from zjlab_agent.platform.cuda_measurements import NvidiaBenchmarker as NvidiaBenchmarker
from zjlab_agent.platform.diagnostics import (
    OptimizationRAGPrescriber as NvidiaRAGPrescriber,
    PlatformBottleneckAnalyzer,
    UtilizationRooflineAnalyzer as NvidiaRooflineAnalyzer,
)
from zjlab_agent.platform.initial_verification import InitialKernelVerifier
from zjlab_agent.platform.interfaces import (
    AcceleratorSpecsProvider,
    KernelProfilerBase,
)
from zjlab_agent.platform.worker_pool import OptimizationWorkerPool


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class NvidiaVerifier(InitialKernelVerifier):
    """Verifies kernel correctness using ``VerificationWorker`` on CUDA."""

    def verify(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: list[str],
    ) -> bool:
        success, error = self._verify_candidate(kernel_code, problem_file, test_code)
        if not success:
            self.logger.error(
                f"Initial kernel failed correctness verification: {error[:200]}"
            )
        else:
            self.logger.info("Initial kernel passed correctness verification")

        return success


# ---------------------------------------------------------------------------
# Worker runner
# ---------------------------------------------------------------------------


class NvidiaWorkerRunner(OptimizationWorkerPool):
    """Use the shared optimization worker pool with CUDA platform defaults."""


# ---------------------------------------------------------------------------
# Worker-level NVIDIA implementations
#
# These wrap the concrete NVIDIA/CUDA classes that live deeper in the
# codebase.  They use lazy delegation so that heavy imports (NCU, GPU
# detection, OpenAI embeddings) only happen on first use, and so that
# instances can be created at manager time with a subset of kwargs.
# ---------------------------------------------------------------------------


class NvidiaAcceleratorSpecsProvider(AcceleratorSpecsProvider):
    """Looks up NVIDIA GPU specs via ``get_gpu_specs``."""

    def get_specs(self, device_name: str | None = None) -> dict[str, Any]:
        from zjlab_agent.diagnostics.signals.device_catalog import (
            get_gpu_specs, require_gpu_name,
        )

        return get_gpu_specs(require_gpu_name(device_name, "device_name"))


class NvidiaKernelProfiler(KernelProfiler, KernelProfilerBase):
    """Configure the NCU implementation for the NVIDIA platform registry."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        ncu_bin_path: str | None = None,
        ncu_timeout_seconds: int | None = None,
        profiling_semaphore: Any | None = None,
    ) -> None:
        root = Path(log_dir) if log_dir else Path(".")
        timeout = DEFAULT_NCU_TIMEOUT_SECONDS if ncu_timeout_seconds is None else ncu_timeout_seconds
        super().__init__(
            logger=logger or logging.getLogger(__name__),
            logs_dir=root,
            artifacts_dir=Path(artifacts_dir) if artifacts_dir else root / "artifacts",
            ncu_bin_path=ncu_bin_path,
            ncu_timeout_seconds=timeout,
            profiling_semaphore=profiling_semaphore,
        )


class NvidiaBottleneckAnalyzer(PlatformBottleneckAnalyzer):
    """Wraps :class:`BottleneckAnalyzer` (LLM-based) with lazy construction.

    The ``provider`` and ``gpu_specs`` dependencies are resolved lazily
    on first use so this class can be instantiated at manager time when
    only ``logger`` and ``openai_model`` are available.
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        openai_model: str = "gpt-5",
        gpu_name: str | None = None,
        roofline_config: Any | None = None,
        num_bottlenecks: int = 1,
    ) -> None:
        super().__init__(
            logger=logger or logging.getLogger(__name__),
            log_dir=Path(log_dir) if log_dir else None,
            openai_model=openai_model,
            gpu_name=gpu_name,
            roofline_config=roofline_config,
            num_bottlenecks=max(1, int(num_bottlenecks)),
        )

    def _resolve_dependencies(self) -> tuple[Any, dict[str, Any]]:
        from utils.providers import get_model_provider
        from zjlab_agent.diagnostics.signals.device_catalog import get_gpu_specs, require_gpu_name

        device = require_gpu_name(self.gpu_name, "gpu_name", detail="for NvidiaBottleneckAnalyzer")
        return get_model_provider(self.openai_model), get_gpu_specs(device)
