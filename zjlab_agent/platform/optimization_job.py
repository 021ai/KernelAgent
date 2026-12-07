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

"""Named process inputs and result publication for one optimization candidate."""

from __future__ import annotations

import os
import sys
import traceback
from dataclasses import dataclass, field
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

from zjlab_agent.artifacts.source_files import stage_problem_source
from zjlab_agent.optimization.round_contracts import WorkerOutcome


@dataclass(frozen=True)
class OptimizationJob:
    worker_id: int
    parent_id: str
    model: str
    gpu_id: int
    platform: str
    workdir: Path
    log_dir: Path
    problem_file: Path
    worker_options: dict[str, Any] = field(repr=False)
    configured_options: dict[str, Any] = field(repr=False)
    optimize_options: dict[str, Any] = field(repr=False)


def _configure_device(job: OptimizationJob) -> None:
    if job.platform != "cuda":
        return
    visible = str(job.gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    print(f"[worker {job.worker_id}] pinned to GPU {job.gpu_id} (CUDA_VISIBLE_DEVICES={visible})", flush=True)


def execute_optimization_job(job: OptimizationJob, output: Queue) -> None:
    _configure_device(job)
    package_root = str(Path(__file__).resolve().parents[2])
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    try:
        from zjlab_agent.optimization.candidate_evaluation import OptimizationWorker

        job.workdir.mkdir(parents=True, exist_ok=True)
        job.log_dir.mkdir(parents=True, exist_ok=True)
        stage_problem_source(job.problem_file, job.workdir)
        worker = OptimizationWorker(
            worker_id=job.worker_id, workdir=job.workdir, log_dir=job.log_dir,
            openai_model=job.model, **job.worker_options, **job.configured_options,
        )
        passed, source, metrics = worker.optimize_kernel(
            problem_file=job.problem_file, max_opt_rounds=1, **job.optimize_options,
        )
        result: WorkerOutcome = {
            "success": passed,
            "worker_id": job.worker_id,
            "kernel_code": source,
            "time_ms": metrics.get("best_time_ms", float("inf")),
            "parent_id": job.parent_id,
            "openai_model": job.model,
            "ptx_hash": metrics.get("best_ptx_hash"),
            "attempt": metrics.get("last_attempt"),
            "attempt_kernel_code": metrics.get("last_attempt_kernel_code"),
            "reflexion": metrics.get("last_reflexion"),
            "hardware": metrics.get("hardware", ""),
            "architecture": metrics.get("architecture", ""),
        }
        output.put(result)
    except Exception as error:
        failure: WorkerOutcome = {
            "success": False,
            "worker_id": job.worker_id,
            "openai_model": job.model,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        output.put(failure)
