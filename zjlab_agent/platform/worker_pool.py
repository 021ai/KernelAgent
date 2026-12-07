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

"""Manage per-round optimization processes across device backends."""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from typing import Any

from zjlab_agent.optimization.round_contracts import CandidateRequest, WorkerOutcome

from .interfaces import WorkerRunner
from .mp_context import primitives_for
from .optimization_job import OptimizationJob, execute_optimization_job


@dataclass(eq=False, repr=False)
class WorkerLaunchSettings:
    openai_model: str
    high_reasoning_effort: bool
    bottleneck_override: str | None

    def launch_settings(self) -> dict[str, Any]:
        return {
            "openai_model": self.openai_model,
            "high_reasoning_effort": self.high_reasoning_effort,
            "bottleneck_override": self.bottleneck_override,
        }


class OptimizationWorkerPool(WorkerLaunchSettings, WorkerRunner):
    """Launch candidates in order and collect their finished results."""

    result_timeout_s = 1800

    def __init__(
        self,
        log_dir: Path,
        logger: logging.Logger,
        benchmark_lock: Any,
        profiling_semaphore: Any,
        openai_model: str,
        high_reasoning_effort: bool,
        bottleneck_override: str | None,
        worker_kwargs: dict[str, Any],
        gpu_ids: list[int] | None = None,
        gpu_locks: dict[int, Any] | None = None,
    ) -> None:
        super().__init__(openai_model, high_reasoning_effort, bottleneck_override)
        self.log_dir, self.logger = log_dir, logger
        self.benchmark_lock = benchmark_lock
        self.profiling_semaphore = profiling_semaphore
        self.worker_kwargs = worker_kwargs
        self.gpu_ids = list(gpu_ids or [0])
        self.gpu_locks = dict(gpu_locks or {})
        self._mp_primitives = primitives_for((worker_kwargs or {}).get("target_platform", "cuda"))

    def _start_candidate(
        self, index: int, candidate: CandidateRequest, *,
        round_num: int, problem_file: Path, test_code: list[str], result_queue: Any,
        pytorch_baseline: float, shared_history: list[dict], shared_reflexions: list[dict],
    ) -> mp.Process:
        workdir = self.log_dir / "workers" / f"w{index}" / f"r{round_num}"
        workdir.mkdir(parents=True, exist_ok=True)
        gpu_id = self.gpu_ids[index % len(self.gpu_ids)]
        device_lock = self.gpu_locks.get(gpu_id, self.benchmark_lock)
        parent = candidate["parent"]
        job = OptimizationJob(
            worker_id=index,
            parent_id=parent.program_id,
            model=candidate.get("openai_model") or self.openai_model,
            gpu_id=gpu_id,
            platform=self.worker_kwargs.get("target_platform", "cuda"),
            workdir=workdir,
            log_dir=workdir / "logs",
            problem_file=problem_file,
            worker_options={
                "high_reasoning_effort": self.high_reasoning_effort,
                "bottleneck_id": candidate["bottleneck_id"],
                "benchmark_lock": device_lock,
                "profiling_semaphore": device_lock,
                "pytorch_baseline_time": pytorch_baseline,
                "bottleneck_override": self.bottleneck_override,
                "prior_history": shared_history,
                "prior_reflexions": shared_reflexions,
            },
            configured_options=self.worker_kwargs,
            optimize_options={
                "kernel_code": parent.kernel_code,
                "test_code": test_code,
                "known_kernel_time": parent.metrics.time_ms,
                "baseline_metrics": candidate.get("baseline_metrics"),
            },
        )
        process = self._mp_primitives.Process(target=execute_optimization_job, args=(job, result_queue))
        process.start()
        return process

    def _collect(self, processes: list[mp.Process], queue: Any) -> list[WorkerOutcome]:
        deadline = time.monotonic() + self.result_timeout_s
        results = []
        while processes:
            for process in processes[:]:
                if not process.is_alive():
                    process.join(timeout=0)
                    process.close()
                    processes.remove(process)
            if not processes:
                # Joined workers have finished flushing the queue feeder.
                while True:
                    try:
                        results.append(queue.get_nowait())
                    except Empty:
                        return results
                    except (OSError, EOFError) as error:
                        self.logger.warning("Unable to finish reading worker results: %s", error)
                        return results
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for process in processes:
                    self.logger.warning("Worker %s timed out, terminating", process.pid)
                break
            try:
                results.append(queue.get(timeout=min(remaining, 0.1)))
            except Empty:
                pass
            except (OSError, EOFError) as error:
                self.logger.warning("Unable to read worker results: %s", error)
                break
        return results

    @staticmethod
    def _terminate_started(processes: list[mp.Process]) -> None:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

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
        if not candidates:
            return []
        output = self._mp_primitives.Queue()
        processes: list[mp.Process] = []
        try:
            for index, candidate in enumerate(candidates):
                processes.append(self._start_candidate(
                    index, candidate, round_num=round_num, problem_file=problem_file,
                    test_code=test_code, result_queue=output, pytorch_baseline=pytorch_baseline,
                    shared_history=shared_history, shared_reflexions=shared_reflexions,
                ))
            results = self._collect(processes, output)
        finally:
            try:
                self._terminate_started(processes)
            finally:
                output.close()
                output.join_thread()
        self.logger.info(
            "Round %s: %s/%s workers succeeded (%s results received)",
            round_num, sum(bool(result.get("success")) for result in results),
            len(candidates), len(results),
        )
        return results
