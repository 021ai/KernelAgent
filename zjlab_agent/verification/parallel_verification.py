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

"""Worker Manager for parallel kernel verification and refinement."""

import tempfile
import multiprocessing as mp
import queue
from pathlib import Path
from typing import Any, Iterator
from contextlib import ExitStack, contextmanager
from zjlab_agent.artifacts.run_logging import close_run_files, timed_run_logger
from zjlab_agent.targets.backends import KernelBundle
from zjlab_agent.platform.mp_context import primitives_for

from .worker_job import VerificationJob, VerificationOptions, execute_verification_job


class WorkerManager(VerificationOptions):
    """Manages multiple verification workers for parallel kernel testing."""

    def __init__(
        self,
        num_workers: int = 4,
        max_rounds: int = 10,
        history_size: int = 8,
        log_dir: str | None = None,
        openai_api_key: str | None = None,
        openai_model: str = "gpt-5",
        high_reasoning_effort: bool = True,
        target_platform: str = "cuda",
        no_cusolver: bool = False,
        test_timeout_s: int = 30,
        kernel_backend: str = "triton",
    ):
        """
        Initialize the worker manager.

        Args:
            num_workers: Number of parallel workers
            max_rounds: Maximum rounds of refinement per worker
            history_size: Number of recent rounds to keep in history
            log_dir: Directory for logging (creates temp dir if None)
            openai_api_key: OpenAI API key for LLM refinement
            openai_model: OpenAI model name
            high_reasoning_effort: Whether to use high reasoning effort for OpenAI models
            target_platform: Target platform ('cuda' or 'xpu')
            no_cusolver: If True, disables cuSolver library usage
            test_timeout_s: Timeout in seconds for test execution
        """
        super().__init__(
            max_rounds, history_size, openai_api_key, openai_model, high_reasoning_effort,
            target_platform, no_cusolver, test_timeout_s, kernel_backend,
        )
        self.num_workers = num_workers
        self.log_dir = Path(log_dir) if log_dir is not None else Path(
            tempfile.mkdtemp(prefix="kernel_verification_logs_")
        )
        self.workers_dir = self.log_dir / "workers"
        self.workers_dir.mkdir(exist_ok=True, parents=True)

        # Setup multiprocessing.  IPC primitives must all come from the
        # *same* context (M1.2): cuda keeps the global default (regression
        # anchor); musa/xpu resolve to spawn so a forked subprocess never
        # inherits a half-initialised accelerator context.
        self._mp_primitives = primitives_for(self.target_platform)
        self.success_event = self._mp_primitives.Event()  # Shared success signal
        self.result_queue = self._mp_primitives.Queue()  # Collecting results
        self.workers: list[mp.Process] = []

        # Setup logger
        self._setup_logging()

    def _setup_logging(self) -> None:
        self.logger = timed_run_logger(__name__, self.log_dir, "manager")

    @contextmanager
    def temp_workdirs(self) -> Iterator[list[Path]]:
        """Create temporary working directories for workers."""
        with ExitStack() as cleanup:
            workdirs = []
            for index in range(self.num_workers):
                workspace = tempfile.TemporaryDirectory(prefix=f"worker_{index}_")
                cleanup.callback(self._release_workdir, workspace)
                workdir = Path(workspace.name)
                workdirs.append(workdir)
                self.logger.info("Created workdir for worker %d: %s", index, workdir)
            yield workdirs

    def _release_workdir(self, workspace: tempfile.TemporaryDirectory) -> None:
        workdir = Path(workspace.name)
        existed = workdir.exists()
        workspace.cleanup()
        if existed:
            self.logger.info("Cleaned up workdir: %s", workdir)

    def run_verification(
        self,
        kernel_seeds: list[str | KernelBundle],
        test_code: list[str],
        problem_description: str,
        session_log_dir: Path | None = None,
    ) -> dict[str, Any] | None:
        """
        Run parallel verification on multiple kernel seeds.

        Args:
            kernel_seeds: List of initial kernel implementations
            test_code: List of test code strings (primary + additional tests)
            problem_description: Description of the problem
            session_log_dir: Optional session directory for worker logs

        Returns:
            Dictionary with successful kernel and metadata, or None
        """
        self.logger.info("Starting verification with %d seeds", len(kernel_seeds))
        self.success_event.clear()
        self.workers = []

        workers_parent_dir = (
            Path(session_log_dir) / "workers" if session_log_dir else self.workers_dir
        )
        workers_parent_dir.mkdir(exist_ok=True)

        with self.temp_workdirs() as workdirs:
            if self.result_queue is None:
                self.result_queue = self._mp_primitives.Queue()
            try:
                for index, (kernel, workdir) in enumerate(zip(kernel_seeds, workdirs)):
                    log_dir = workers_parent_dir / f"worker_{index}"
                    log_dir.mkdir(exist_ok=True)
                    job = VerificationJob(
                        worker_id=index,
                        workdir=workdir,
                        log_dir=log_dir,
                        kernel_code=kernel,
                        test_code=test_code,
                        problem_description=problem_description,
                        worker_options=self.worker_options(),
                    )
                    process = self._mp_primitives.Process(
                        target=execute_verification_job,
                        args=(job, self.success_event, self.result_queue),
                    )
                    process.start()
                    self.workers.append(process)
                    self.logger.info("Started worker %d", index)
                return self._collect_success()
            except BaseException:
                self.success_event.set()
                raise
            finally:
                try:
                    for process in self.workers:
                        process.join(timeout=5.0)
                        if process.is_alive():
                            self.logger.warning("Terminating worker %s", process.pid)
                            self._stop_worker(process)
                finally:
                    self._close_result_queue()

    def _collect_success(self) -> dict[str, Any] | None:
        """Read all available results until the first success or worker exit."""
        while True:
            workers_running = any(process.is_alive() for process in self.workers)
            try:
                if workers_running:
                    result = self.result_queue.get(timeout=1.0)
                else:
                    result = self.result_queue.get_nowait()
            except queue.Empty:
                if workers_running:
                    continue
                return None

            if result["success"]:
                self.logger.info("Worker %s succeeded!", result["worker_id"])
                self.success_event.set()
                return result

    @staticmethod
    def _stop_worker(process: mp.Process) -> None:
        process.terminate()
        process.join(timeout=5.0)
        if process.is_alive():
            process.kill()
            process.join()

    def _close_result_queue(self) -> None:
        if self.result_queue is not None:
            self.result_queue.close()
            self.result_queue.join_thread()
            self.result_queue = None

    def cleanup(self):
        """Stop active workers and release their result channel."""
        try:
            for process in self.workers:
                if process.is_alive():
                    self._stop_worker(process)
            self.workers.clear()
            self._close_result_queue()
        finally:
            close_run_files(self.logger)
