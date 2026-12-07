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

"""Spawn-safe inputs and entry point for a kernel verification job."""

from dataclasses import dataclass, field, fields
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any

from zjlab_agent.targets.backends import KernelBundle


@dataclass(eq=False, repr=False)
class VerificationOptions:
    max_rounds: int
    history_size: int
    openai_api_key: str | None = field(repr=False)
    openai_model: str
    high_reasoning_effort: bool
    target_platform: str
    no_cusolver: bool
    test_timeout_s: int
    kernel_backend: str

    def worker_options(self) -> dict[str, Any]:
        return {option.name: getattr(self, option.name) for option in fields(VerificationOptions)}


@dataclass(frozen=True)
class VerificationJob:
    worker_id: int
    workdir: Path
    log_dir: Path
    kernel_code: str | KernelBundle = field(repr=False)
    test_code: list[str] = field(repr=False)
    problem_description: str = field(repr=False)
    worker_options: dict[str, Any] = field(repr=False)


def execute_verification_job(job: VerificationJob, success_event: Event, result_queue: Queue) -> None:
    from .candidate_validation import VerificationWorker

    worker = VerificationWorker(
        worker_id=job.worker_id,
        workdir=job.workdir,
        log_dir=job.log_dir,
        **job.worker_options,
    )
    result_queue.put(worker.run(
        kernel_code=job.kernel_code,
        test_code=job.test_code,
        problem_description=job.problem_description,
        success_event=success_event,
    ))
