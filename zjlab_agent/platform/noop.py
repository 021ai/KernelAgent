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

"""No-op implementations of platform interfaces.

These pass the input kernel through unchanged, making them useful for:
- Dry-run testing of the optimisation pipeline
- CI environments without GPU hardware
- Integration tests that exercise the manager/worker plumbing
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, TYPE_CHECKING, TypeVar

from zjlab_agent.optimization.round_contracts import CandidateRequest, WorkerOutcome
from zjlab_agent.optimization.search.archive.models import ProgramEntry, program_runtime

from zjlab_agent.measurement.counters.report import DEFAULT_PROFILE_RETRIES

from zjlab_agent.platform.interfaces import (
    AcceleratorSpecsProvider,
    BottleneckAnalyzerBase,
    KernelBenchmarker,
    ProfileCounters,
    KernelProfilerBase,
    KernelVerifier,
    RAGPrescriberBase,
    RooflineAnalyzerBase,
    RooflineResult as RooflineResult,
    WorkerRunner,
)

if TYPE_CHECKING:
    from zjlab_agent.knowledge.graph.base import OptNode

logger = logging.getLogger(__name__)

_Result = TypeVar("_Result")


def _skip(operation: str, result: _Result, *, display: str | None = None) -> _Result:
    logger.info("[noop] Skipping %s — returning %s", operation, result if display is None else display)
    return result


def _unchanged_result(worker_id: int, parent: ProgramEntry) -> WorkerOutcome:
    return {
        "success": True,
        "worker_id": worker_id,
        "kernel_code": parent.kernel_code,
        "time_ms": program_runtime(parent),
        "parent_id": parent.program_id,
        "attempt": None,
        "reflexion": None,
    }


# ---------------------------------------------------------------------------
# Manager-level no-ops
# ---------------------------------------------------------------------------


class _DryRunComponent:
    """Accept shared worker context at the same construction boundary."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()


class NoOpVerifier(_DryRunComponent, KernelVerifier):
    """Always reports the kernel as correct."""

    def verify(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: Sequence[str],
    ) -> bool:
        return _skip("verification", True)


class NoOpBenchmarker(_DryRunComponent, KernelBenchmarker):
    """Returns a placeholder time (``1.0 ms``) for every benchmark.

    Returning a finite time (rather than ``inf``) ensures the strategy
    records the initial kernel as a valid baseline so the pipeline can
    report success at the end of the run.
    """

    _PLACEHOLDER_MS = 1.0

    def _placeholder_time(self, workload: str) -> float:
        return _skip(f"{workload} benchmark", self._PLACEHOLDER_MS, display=f"{self._PLACEHOLDER_MS:.1f} ms")

    def benchmark_kernel(self, kernel_code: str, problem_file: Path) -> float:
        return self._placeholder_time("kernel")

    def benchmark_reference(self, problem_file: Path) -> float:
        return self._placeholder_time("reference")

    def benchmark_reference_compiled(self, problem_file: Path) -> float:
        return self._placeholder_time("compiled")


class NoOpWorkerRunner(_DryRunComponent, WorkerRunner):
    """Returns the parent kernel unchanged (no actual optimisation).

    Each candidate yields a ``success: True`` result with the parent's
    kernel code and timing, so the strategy sees "no improvement" and
    terminates normally.
    """

    def run_workers(
        self,
        candidates: list[CandidateRequest],
        round_num: int,
        problem_file: Path,
        test_code: list[str],
        pytorch_baseline: float,
        shared_history: list[dict],
        shared_reflexions: list[dict],
    ) -> list[WorkerOutcome]:
        logger.info(
            "[noop] Returning %d candidate(s) unchanged (round %d)",
            len(candidates),
            round_num,
        )
        return [
            _unchanged_result(worker_id, candidate["parent"])
            for worker_id, candidate in enumerate(candidates)
        ]


# ---------------------------------------------------------------------------
# Worker-level no-ops
# ---------------------------------------------------------------------------


class NoOpSpecsProvider(AcceleratorSpecsProvider):
    """Returns a minimal stub GPU spec dict."""

    _unmeasured_specs = {
        "architecture": "noop",
        "peak_fp32_tflops": 0.0,
        "peak_memory_bw_gbps": 0.0,
        "sm_count": 0,
    }

    def get_specs(self, device_name: str | None = None) -> dict[str, Any]:
        return {"name": device_name or "noop", **self._unmeasured_specs}


class NoOpProfiler(_DryRunComponent, KernelProfilerBase):
    """Always reports profiling as failed (returns ``None``)."""

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = DEFAULT_PROFILE_RETRIES,
    ) -> ProfileCounters | None:
        return _skip("profiling", None)


class NoOpRooflineAnalyzer(RooflineAnalyzerBase):
    """Reports zero efficiency and always signals stop."""

    unmeasured_stop_reason = "noop roofline — always stop"


class NoOpBottleneckAnalyzer(_DryRunComponent, BottleneckAnalyzerBase):
    """Returns an empty bottleneck list (no diagnosis)."""

    @cached_property
    def roofline(self) -> NoOpRooflineAnalyzer:
        return NoOpRooflineAnalyzer()

    def _unavailable_diagnosis(self) -> list[Any]:
        return _skip("bottleneck analysis", super()._unavailable_diagnosis())


class NoOpRAGPrescriber(_DryRunComponent, RAGPrescriberBase):
    """Returns no RAG results."""

    def build_context(
        self, opt_node: OptNode | None, *, max_chars: int = 8192, max_code_examples: int = 2,
    ) -> str:
        return ""
