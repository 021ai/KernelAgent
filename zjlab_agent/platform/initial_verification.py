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

"""Stage the initial test workspace and run one correctness check."""

from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any

from zjlab_agent.artifacts.source_files import stage_problem_source
from zjlab_agent.targets.backends import KernelBundle, get_kernel_backend

from .interfaces import KernelVerifier


def verify_initial_candidate(
    log_dir: Path,
    kernel: str | KernelBundle,
    problem_file: Path,
    tests: list[str],
    *,
    native_musa: bool = False,
) -> tuple[bool, str, list[Any]]:
    from zjlab_agent.verification.candidate_validation import VerificationWorker

    workspace = log_dir / "initial_verify"
    workspace.mkdir(parents=True, exist_ok=True)
    stage_problem_source(problem_file, workspace, preserve_metadata=native_musa)
    worker_options: dict[str, Any] = {}
    if native_musa:
        backend = get_kernel_backend("musa")
        worker_options = {
            "target_platform": "musa",
            "kernel_backend": backend.name,
            "test_timeout_s": backend.verification_timeout_s,
        }
    worker = VerificationWorker(
        worker_id=-1, workdir=workspace, log_dir=workspace, **worker_options,
    )
    description = problem_file.read_text(encoding="utf-8" if native_musa else None)
    success, _, error = worker.verify_with_refinement(kernel, tests, description, 0)
    return success, error, getattr(worker, "last_case_results", [])


@dataclass(eq=False, repr=False)
class InitialKernelVerifier(KernelVerifier):
    """Stage an initial candidate and retain its case verification results."""

    log_dir: Path
    logger: Logger
    _native_musa = False

    def __post_init__(self) -> None:
        self.log_dir = Path(self.log_dir)

    def _verify_candidate(
        self, candidate: str | KernelBundle, problem_file: Path, tests: list[str],
    ) -> tuple[bool, str]:
        success, error, self.last_case_results = verify_initial_candidate(
            self.log_dir, candidate, problem_file, tests, native_musa=self._native_musa,
        )
        return success, error
