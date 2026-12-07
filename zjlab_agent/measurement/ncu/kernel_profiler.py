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

"""Profiles Triton kernels using NVIDIA Nsight Compute (NCU)."""

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from zjlab_agent.measurement.counters.report import (
    DEFAULT_PROFILE_RETRIES, ProfileMetadata, ProfileReport, profiling_slot, query_profiler_version,
)
from zjlab_agent.measurement.counters.ncu_profiler import (
    load_ncu_metrics,
    metrics_to_prompt,
    profile_triton_kernel,
)

from zjlab_agent.measurement.ncu.ncu_runtime import DEFAULT_NCU_TIMEOUT_SECONDS, NcuRuntime

# Default timeout for waiting on profiling semaphore (15 minutes)
# If exceeded, profiling is skipped for this round to prevent deadlocks
DEFAULT_SEMAPHORE_TIMEOUT_SECONDS = 900


@dataclass
class ProfilerMetadata(ProfileMetadata):
    ncu_version: str | None


class ProfilerResults(ProfileReport[ProfilerMetadata]):
    """NCU metrics and provenance for one round."""


class KernelProfiler(NcuRuntime):
    def __init__(
        self,
        logger: logging.Logger,
        artifacts_dir: Path,
        logs_dir: Path,
        ncu_bin_path: str | None = None,
        ncu_timeout_seconds: int = DEFAULT_NCU_TIMEOUT_SECONDS,
        profiling_semaphore: Any | None = None,
    ):
        """
        Initialize the kernel profiler.

        Args:
            logger: Logger instance
            artifacts_dir: Directory for optimization artifacts
            logs_dir: Directory for saving profiling logs
            ncu_bin_path: Path to NCU binary (auto-detect if None)
            ncu_timeout_seconds: Timeout for NCU profiling in seconds
            profiling_semaphore: Semaphore to limit concurrent NCU profiling.
                NCU requires exclusive GPU access, so this should typically be
                set to 1 to serialize profiling across all workers.
        """
        super().__init__(ncu_bin_path, ncu_timeout_seconds, profiling_semaphore)
        self.logger = logger
        self.artifacts_dir, self.logs_dir = artifacts_dir, logs_dir
        self._prepared_artifacts_dir: Path | None = None

    def prepare_artifacts(self) -> None:
        """Make the active workspace available before creating a wrapper."""
        if self._prepared_artifacts_dir != self.artifacts_dir:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            self._prepared_artifacts_dir = self.artifacts_dir

    @cached_property
    def wrapper_factory(self):
        from zjlab_agent.measurement.ncu.ncu_wrapper_factory import NCUWrapperFactory

        return NCUWrapperFactory(self.logger)

    @cached_property
    def ncu_version(self) -> str | None:
        try:
            for line in query_profiler_version(self.ncu_bin_path or "ncu").splitlines():
                if line.startswith("Version "):
                    return line.split()[1]
        except Exception as exc:
            self.logger.debug("Failed to get NCU version: %s", exc)
        return None

    def _wait_with_backoff(self, attempt: int) -> None:
        delay = 1 << attempt
        self.logger.warning("Retrying in %ss...", delay)
        time.sleep(delay)

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = DEFAULT_PROFILE_RETRIES,
    ) -> ProfilerResults | None:
        """
        Profile kernel with NCU (with retry logic).

        NCU profiling can fail due to GPU contention or transient issues.
        This method automatically retries with exponential backoff.

        If a profiling_semaphore was provided, this method will acquire it
        before profiling to limit concurrent NCU operations (NCU requires
        exclusive GPU access).

        Args:
            kernel_file: Path to kernel file
            problem_file: Path to problem file
            round_num: Current optimization round number (used for file naming
                and tracking which optimization iteration this profiling belongs to)
            max_retries: Maximum number of retry attempts (default: 2)

        Returns:
            ProfilerResults containing metrics and metadata, or None on failure

        Example:
            >>> profiler = KernelProfiler(logger, artifacts_dir, logs_dir)
            >>> results = profiler.profile_kernel(
            ...     Path("kernel.py"), Path("problem.py"), round_num=1
            ... )
            >>> if results:
            ...     print(f"DRAM throughput: {results.metrics['dram__throughput']}")
        """
        self.prepare_artifacts()
        wrapper_file = self.wrapper_factory.create_ncu_wrapper(
            kernel_file, problem_file, self.artifacts_dir
        )

        semaphore = self.profiling_semaphore
        if semaphore is not None:
            self.logger.info(f"[Round {round_num}] Waiting for profiling semaphore...")
        acquired = False
        try:
            with profiling_slot(semaphore, DEFAULT_SEMAPHORE_TIMEOUT_SECONDS) as granted:
                if not granted:
                    self.logger.warning(
                        f"[Round {round_num}] Semaphore timeout after {DEFAULT_SEMAPHORE_TIMEOUT_SECONDS}s, "
                        "skipping profiling for this round"
                    )
                    return None
                acquired = semaphore is not None
                if acquired:
                    self.logger.info(f"[Round {round_num}] Acquired profiling semaphore")
                return self._profile_kernel_impl(
                    wrapper_file, kernel_file, problem_file, round_num, max_retries,
                )
        finally:
            if acquired:
                self.logger.debug(f"[Round {round_num}] Released profiling semaphore")

    def _profile_kernel_impl(
        self,
        wrapper_file: Path,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int,
    ) -> ProfilerResults | None:
        """Internal implementation of profile_kernel (called with semaphore held)."""

        for attempt in range(1, max_retries + 1):
            self.logger.info(f"[Round {round_num}] NCU profiling attempt {attempt}/{max_retries}...")
            try:
                results = self._profile_once(wrapper_file, kernel_file, problem_file, round_num)
                self._save_profiler_results(results)
            except FileNotFoundError as exc:
                self.logger.error(f"❌ File not found during profiling: {exc}")
                return None
            except Exception as exc:
                final = attempt == max_retries
                self._log_attempt_failure(exc, attempt, max_retries, final)
                if final:
                    return None
                self._wait_with_backoff(attempt)
            else:
                self.logger.info(f"✅ NCU profiling completed for round {round_num}")
                return results
        self.logger.error(
            f"❌ NCU profiling failed after {max_retries} attempts for round {round_num}"
        )
        return None

    def _profile_once(
        self, wrapper: Path, kernel: Path, problem: Path, round_num: int
    ) -> ProfilerResults:
        csv_file = profile_triton_kernel(
            benchmark_script=wrapper,
            workdir=self.artifacts_dir,
            out_csv=f"ncu_round_{round_num}.csv",
            **self.command_options(),
        )
        dataframe = load_ncu_metrics(csv_file, select="last")
        return ProfilerResults(
            dataframe,
            json.loads(metrics_to_prompt(dataframe)),
            ProfilerMetadata(
                str(kernel), str(problem), round_num,
                datetime.utcnow().isoformat() + "Z", self.ncu_version,
            ),
        )

    def _log_attempt_failure(self, error: Exception, attempt: int, retries: int, final: bool) -> None:
        label = f"attempt {attempt}/{retries}"
        if isinstance(error, subprocess.TimeoutExpired):
            prefix = f"NCU profiling timed out after {self.ncu_timeout_seconds}s"
            message = f"❌ {prefix} (final {label})" if final else f"{prefix} ({label})"
        elif isinstance(error, json.JSONDecodeError):
            label = "final attempt" if final else label
            mark = "❌ " if final else ""
            message = f"{mark}Failed to parse NCU metrics ({label}): {error}"
        else:
            if final:
                self.logger.error(
                    f"❌ Unexpected error during profiling (final attempt): {error}", exc_info=True,
                )
                return
            message = f"Unexpected error during profiling ({label}): {error}"
        (self.logger.error if final else self.logger.debug)(message)

    def _save_profiler_results(self, results: ProfilerResults) -> None:
        path = self.logs_dir / f"round{results.metadata.round_num:03d}_ncu_metrics.json"
        results.save(path)
        self.logger.debug(f"Saved metrics with metadata: {path}")
