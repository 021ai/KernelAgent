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

"""Unified benchmarking for Triton kernels and PyTorch baselines.

This module consolidates kernel and PyTorch benchmarking with improved timing
utilities, L2 cache clearing, and comprehensive statistics.
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from functools import partial
from pathlib import Path
from typing import Any, Optional

import torch

from zjlab_agent.optimization.search.kernel_identity import (
    ptx_hash_from_cache,
)

from zjlab_agent.case_suite import benchmark_cases

from zjlab_agent.measurement.benchmark.benchmark_report import kernel_measurement
from zjlab_agent.measurement.benchmark.device_events import (
    DEFAULT_REPEAT, DEFAULT_WARMUP, TimingBudget, measure_event_windows, warm_up_workload,
)
from zjlab_agent.measurement.benchmark.device_lock import DeviceBenchmarkLock
from zjlab_agent.measurement.benchmark.timing import (
    compute_timing_stats,
    import_module,
    prepare_pytorch_model,
    time_with_cuda_events,
    time_with_triton_do_bench,
)


def create_cuda_benchmarker(
    logger: logging.Logger,
    artifacts_dir: Path,
    benchmark_lock: Any,
    *,
    worker_id: int,
    timing: TimingBudget,
) -> "Benchmark":
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return Benchmark(
        logger, artifacts_dir, benchmark_lock, worker_id=worker_id, **timing.timing_arguments(),
    )


class Benchmark(TimingBudget):
    """Unified benchmark for Triton kernels and PyTorch baselines.

    Supports two modes:
    1. Subprocess mode: Runs benchmarks in isolated processes (for compatibility)
    2. Direct mode: Uses in-process timing utilities (faster, more flexible)
    """

    def __init__(
        self,
        logger: logging.Logger,
        artifacts_dir: Path,
        benchmark_lock: Any,
        worker_id: int = 0,
        warmup: int = DEFAULT_WARMUP,
        repeat: int = DEFAULT_REPEAT,
        timing_method: str = "cuda_event",
    ):
        """Initialize the benchmark.

        Args:
            logger: Logger instance
            artifacts_dir: Directory for benchmark artifacts
            benchmark_lock: Shared lock to serialize GPU benchmarking
            worker_id: Worker ID
            warmup: Number of warmup iterations (or warmup time in ms for do_bench)
            repeat: Number of repeat iterations (or rep time in ms for do_bench)
            timing_method: Timing method ("cuda_event", "do_bench", "host_time")
        """
        super().__init__(warmup, repeat)
        self.timing_method = timing_method
        self._device_lock = DeviceBenchmarkLock(benchmark_lock, logger, worker_id)
        self.logger = logger
        self.artifacts_dir = artifacts_dir

    def benchmark_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        baseline_file: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Benchmark Triton kernel performance using subprocess isolation.

        Uses subprocess for crash protection of potentially buggy kernels.

        Args:
            kernel_file: Path to kernel file
            problem_file: Path to problem file
            baseline_file: Path to baseline kernel (optional)

        Returns:
            Dictionary with benchmark results:
                - time_ms: Mean time in ms
                - speedup: Speedup vs baseline
        """
        failure = {"time_ms": float("inf"), "speedup": 0.0, "ptx_hash": None}
        try:
            with self._device_lock.hold():
                self.artifacts_dir.mkdir(parents=True, exist_ok=True)
                with (
                    tempfile.TemporaryDirectory(prefix="triton_cache_bench_", ignore_cleanup_errors=True) as cache,
                    tempfile.TemporaryDirectory(prefix=".benchmark-", dir=self.artifacts_dir) as workspace,
                ):
                    cache_path = Path(cache)
                    result = self._run_benchmark(
                        kernel_file, problem_file, Path(workspace), cache_path, bool(baseline_file),
                    )
                    if result is None:
                        return failure
                    result["ptx_hash"] = ptx_hash_from_cache(cache_path)
                    return result
        except Exception as error:
            self.logger.error(f"Kernel benchmark failed: {error}")
            return failure

    def _run_benchmark(
        self,
        kernel_file: Path,
        problem_file: Path,
        workspace: Path,
        cache_path: Path,
        baseline: bool,
    ) -> dict[str, Any] | None:
        report = workspace / "benchmark_results.json"
        published = self.artifacts_dir / report.name

        # The PAR launcher must use the same bootstrapped interpreter as profiling.
        python = os.environ.get("KERNEL_PROFILER_PYTHON") or sys.executable
        cmd = [
            python, str(Path(__file__).with_name("kernel_subprocess.py")),
            "--problem", str(problem_file),
            "--kernel", str(kernel_file),
            *self.timing_flags(),
            "--json", str(report),
            "--quiet",
        ]
        if baseline:
            cmd.append("--baseline")

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
            env={**os.environ, "TRITON_CACHE_DIR": str(cache_path)},
        )
        try:
            if result.returncode:
                message = result.stderr.strip() or result.stdout.strip() or "Unknown error"
                self.logger.error(f"Kernel benchmark failed: {message}")
                return None
            return kernel_measurement(json.loads(report.read_text()), kernel_file.stem)
        finally:
            # Keep the diagnostic report at its established path, even for failed candidates.
            # Read this invocation's private report before publishing it.
            if report.is_file():
                report.replace(published)

    def benchmark_pair(self, parent, candidate, problem_file):
        from zjlab_agent.measurement_policy import interleaved_pair
        with self._device_lock.hold():
            return interleaved_pair(
                lambda path: self.benchmark_kernel(path, problem_file), parent, candidate,
            )

    def _time_reference(self, invoke) -> dict[str, Any]:
        if self.timing_method == "do_bench":
            times = time_with_triton_do_bench(invoke, [], warmup=self.warmup, rep=self.repeat)
        else:
            times = time_with_cuda_events(
                invoke, [], num_warmup=self.warmup, num_trials=self.repeat, clear_cache=True
            )
        stats = compute_timing_stats(times)
        return {"time_ms": stats["mean"], "stats": stats}

    def benchmark_pytorch(
        self, problem_file: Path, dtype: Optional[torch.dtype] = None,
    ) -> dict[str, Any]:
        """Measure the eager reference."""
        return self._benchmark_reference(problem_file, dtype, compiled=False)

    def benchmark_pytorch_compile(
        self, problem_file: Path, dtype: Optional[torch.dtype] = None,
    ) -> dict[str, Any]:
        """Measure the compiled reference where its input contract permits."""
        return self._benchmark_reference(problem_file, dtype, compiled=True)

    def _benchmark_reference(
        self, problem_file: Path, dtype: Optional[torch.dtype], *, compiled: bool,
    ) -> dict[str, Any]:
        label = "PyTorch compile" if compiled else "PyTorch baseline"
        module_name = "explicit_compiled_reference" if compiled else "explicit_pytorch_reference"
        try:
            with self._device_lock.hold():
                reference = import_module(problem_file, module_name)
                target = getattr(reference, "KERNELAGENT_OPTIMIZATION_TARGET", "forward")
                if hasattr(reference, "get_test_cases") or target == "backward":
                    if compiled:
                        self.logger.info(
                            "Compiled baseline skipped: primary-only timing cannot represent an explicit suite"
                        )
                        return {
                            "time_ms": float("inf"),
                            "reason": "explicit_suite_compile_baseline_not_supported",
                        }
                    measure = partial(
                        measure_event_windows, runtime=torch.cuda,
                        **self.timing_arguments(),
                    )
                    return benchmark_cases(reference, None, "cuda", target, measure)

                model, inputs = prepare_pytorch_model(problem_file=problem_file, device="cuda", dtype=dtype)
                if compiled:
                    model = torch.compile(model)
                    warm_up_workload(partial(model, *inputs), 3)
                    torch.cuda.synchronize()
                return self._time_reference(lambda: model(*inputs))
        except Exception as error:
            self.logger.error("%s benchmark failed: %s", label, error)
            self.logger.error(traceback.format_exc())
            return {"time_ms": float("inf")}
