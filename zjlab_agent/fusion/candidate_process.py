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

"""Multiprocessing execution for composition candidates."""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
from contextlib import suppress
from pathlib import Path

from .child_runtime import execute_candidate


def signal_process_group(pid: int, event: signal.Signals) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, event)


def _stop_candidate_group(pid: int) -> None:
    signal_process_group(pid, signal.SIGTERM)
    time.sleep(0.1)
    signal_process_group(pid, signal.SIGKILL)


def record_completion(directory: Path) -> float:
    finished = time.time()
    with suppress(Exception):
        (directory / "EXEC_FINISHED").write_text(str(finished), encoding="utf-8")
    return finished


def _run_candidate_multiprocess(
    exec_filename: str,
    run_dir: Path,
    argv: list[str],
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    t_started: float,
    timeout_s: float,
    cancel_event: threading.Event | None,
) -> tuple[int, float]:
    """Run candidate with multiprocessing.Process."""
    p = multiprocessing.Process(
        target=execute_candidate,
        args=(exec_filename, run_dir, argv, env, stdout_path, stderr_path),
    )
    p.start()

    rc: int
    try:
        while True:
            p.join(timeout=0.1)
            if not p.is_alive():
                rc = p.exitcode if p.exitcode is not None else 0
                break

            cancelled = cancel_event is not None and cancel_event.is_set()
            if cancelled or time.time() - t_started > timeout_s:
                _stop_candidate_group(p.pid)
                p.join(timeout=1.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=1.0)
                rc = p.exitcode if p.exitcode is not None else -9
                break
    finally:
        t_finished = record_completion(run_dir)

    return rc, t_finished
