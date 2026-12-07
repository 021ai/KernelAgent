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

"""Abstract interfaces for platform-specific optimization components.

These interfaces define the seams where platform-specific code
(NVIDIA CUDA/NCU, AMD ROCm, Intel XPU, etc.) enters the optimization
manager. Implement these to support a new backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, NoReturn, Protocol, TYPE_CHECKING, TypeVar

from ..optimization.round_contracts import CandidateRequest, WorkerOutcome
from zjlab_agent.measurement.counters.report import DEFAULT_PROFILE_RETRIES
from zjlab_agent.diagnostics.roofline.result_record import RooflineRecord, stop_decision

if TYPE_CHECKING:
    from zjlab_agent.knowledge.graph.base import OptNode
    from zjlab_agent.diagnostics.signals.judger_prompt import BottleneckResult
    from zjlab_agent.diagnostics.roofline.ncu_roofline import RooflineAnalyzer


class ProfileCounters(Protocol):
    """The metrics available to the optimization stages after profiling."""

    @property
    def metrics(self) -> dict[str, Any]:
        ...


KnowledgeScores = Mapping["OptNode", float] | Sequence[float]


def _unimplemented_component(component: object, method: str) -> NoReturn:
    raise NotImplementedError(f"{type(component).__name__} must implement {method}()")


_Scores = TypeVar("_Scores")
KnowledgeResult = tuple["OptNode | None", _Scores]


def empty_knowledge_result(scores: _Scores) -> tuple[None, _Scores]:
    """Build the empty match while preserving the caller's score collection."""
    return None, scores


class KernelVerifier(ABC):
    """Verifies kernel correctness before optimization begins."""

    @abstractmethod
    def verify(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: Sequence[str],
    ) -> bool:
        """Check that *kernel_code* produces correct results.

        Args:
            kernel_code: Kernel source code to verify.
            problem_file: Path to ``problem.py`` defining Model and get_inputs().
            test_code: List of test code strings (primary + additional tests).

        Returns:
            ``True`` if the kernel passes verification.
        """
        _unimplemented_component(self, "verify")


class KernelBenchmarker(ABC):
    """Benchmarks kernels and reference implementations."""

    @abstractmethod
    def benchmark_kernel(
        self,
        kernel_code: str,
        problem_file: Path,
    ) -> float:
        """Benchmark a kernel and return its execution time.

        Args:
            kernel_code: Kernel source code to benchmark.
            problem_file: Path to ``problem.py``.

        Returns:
            Execution time in milliseconds, or ``float("inf")`` on failure.
        """
        _unimplemented_component(self, "benchmark_kernel")

    @abstractmethod
    def benchmark_reference(
        self,
        problem_file: Path,
    ) -> float:
        """Benchmark the eager reference implementation (e.g. PyTorch eager).

        Args:
            problem_file: Path to ``problem.py``.

        Returns:
            Execution time in milliseconds, or ``float("inf")`` on failure.
        """
        _unimplemented_component(self, "benchmark_reference")

    def benchmark_reference_compiled(
        self,
        problem_file: Path,
    ) -> float:
        """Return an unavailable timing unless the backend supports compiling the reference."""
        return float("inf")


class WorkerRunner(ABC):
    """Spawns and manages optimization workers for a single round."""

    @abstractmethod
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
        """Run optimization workers for one round and collect results.

        Each *candidate* dict contains at least:
        - ``parent``: a ``ProgramEntry`` with the kernel to optimize from
        - ``bottleneck_id``: which bottleneck direction to explore

        Each result dict should contain at least:
        - ``success``: bool
        - ``worker_id``: int
        - ``kernel_code``: str | None
        - ``time_ms``: float
        - ``parent_id``: str
        - ``attempt``: dict | None  (for shared history)
        - ``reflexion``: dict | None  (for shared reflexions)

        Args:
            candidates: Candidate specs from the search strategy.
            round_num: Current round number.
            problem_file: Path to ``problem.py``.
            test_code: List of test code strings (primary + additional tests).
            pytorch_baseline: PyTorch eager baseline time in ms.
            shared_history: Recent optimization attempt history.
            shared_reflexions: Recent reflexion entries.

        Returns:
            List of per-worker result dicts.
        """
        _unimplemented_component(self, "run_workers")


# =====================================================================
# Inner-worker component interfaces
#
# These define the seams *inside* each optimization worker where
# platform-specific profiling, analysis, and hardware description enter.
# They can be injected into ``OptimizationWorker`` via its constructor
# (which propagates through ``worker_kwargs`` from the manager level).
# =====================================================================


class AcceleratorSpecsProvider(ABC):
    """Provides hardware specifications for the target accelerator."""

    @abstractmethod
    def get_specs(self, device_name: str | None = None) -> dict[str, Any] | None:
        """Return hardware specs for the named device.

        Args:
            device_name: Device identifier (e.g. ``"NVIDIA H100 NVL 94GB"``).
                         ``None`` means auto-detect.

        Returns:
            Dict with keys like ``name``, ``architecture``,
            ``peak_fp32_tflops``, ``peak_memory_bw_gbps``, ``sm_count``, etc. ``None`` means the device is absent from the catalog.
        """
        _unimplemented_component(self, "get_specs")


class KernelProfilerBase(ABC):
    """Profiles a compiled kernel to collect hardware performance counters."""

    @abstractmethod
    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = DEFAULT_PROFILE_RETRIES,
    ) -> ProfileCounters | None:
        """Profile a kernel and return results.

        The return value should be compatible with the
        ``ProfilerResults`` protocol (has ``.metrics`` dict attribute).

        Args:
            kernel_file: Path to the kernel source file.
            problem_file: Path to ``problem.py``.
            round_num: Current optimisation round (used for file naming).
            max_retries: Maximum retry attempts on transient failures.

        Returns:
            Profiler results object, or ``None`` if profiling failed.
        """
        _unimplemented_component(self, "profile_kernel")


@dataclass(frozen=True)
class RooflineResult(RooflineRecord):
    """Lightweight, dependency-free roofline analysis result.

    Platform implementations may return their own richer type from
    ``RooflineAnalyzerBase.analyze()`` as long as it satisfies the same
    attribute protocol.  This dataclass is the canonical minimal
    implementation and is used by the noop platform.
    """

    efficiency_pct: float = 0.0
    compute_sol_pct: float = 0.0
    memory_sol_pct: float = 0.0
    bottleneck: str = "unknown"
    at_roofline: bool = False
    headroom_pct: float = 100.0
    uses_tensor_cores: bool = False
    warnings: list[str] = field(default_factory=list)


class RooflineAnalyzerBase(ABC):
    """Manage a backend's optional utilization analysis session."""

    unmeasured_stop_reason = ""

    def _create_analyzer(self) -> RooflineAnalyzer | None:
        return None

    @cached_property
    def _analyzer(self) -> RooflineAnalyzer | None:
        return self._create_analyzer()

    def analyze(self, ncu_metrics: dict[str, Any]) -> RooflineRecord:
        analyzer = self._analyzer
        if analyzer is None:
            return RooflineResult.unmeasured()
        return analyzer.analyze(ncu_metrics)

    def should_stop(self, result: RooflineRecord) -> tuple[bool, str]:
        analyzer = self._analyzer
        if analyzer is None:
            return stop_decision(self.unmeasured_stop_reason)
        return analyzer.should_stop(result)

    def reset_history(self) -> None:
        """Reset a session only after it has been initialized."""
        analyzer = vars(self).get("_analyzer")
        if analyzer is not None:
            analyzer.reset_history()


class BottleneckAnalyzerBase(ABC):
    """Provide an empty diagnosis when a platform has no diagnostic model."""

    @cached_property
    def roofline(self) -> RooflineAnalyzerBase:
        return RooflineAnalyzerBase()

    def analyze(
        self,
        kernel_code: str,
        ncu_metrics: dict[str, Any],
        round_num: int = 0,
        roofline_result: RooflineRecord | None = None,
    ) -> Sequence[BottleneckResult]:
        """Return the backend's result when diagnosis is unavailable."""
        return self._unavailable_diagnosis()

    def _unavailable_diagnosis(self) -> list[BottleneckResult]:
        return []


class RAGPrescriberBase(ABC):
    """Retrieves optimisation patterns from a knowledge base."""

    def retrieve(self, query: str) -> KnowledgeResult[KnowledgeScores]:
        """Return an empty result when the backend has no knowledge index."""
        return empty_knowledge_result([])

    @abstractmethod
    def build_context(
        self, opt_node: OptNode | None, *, max_chars: int = 8192, max_code_examples: int = 2,
    ) -> str:
        """Build an LLM-consumable context string from *opt_node*.

        Returns:
            Technique descriptions and code examples as a string.
        """
        ...
