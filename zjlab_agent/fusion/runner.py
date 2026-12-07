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
from __future__ import annotations

import os
import random
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from zjlab_agent.targets.backends import KernelBundle

from ..artifacts.bundles import write_bundle_files
from ..artifacts.files import read_text_prefix
from .candidate_process import (
    _run_candidate_multiprocess, record_completion, signal_process_group,
)
from .child_runtime import write_network_guard

STDOUT_MAX_TAIL = 20000  # bytes
STDERR_MAX_TAIL = 20000  # bytes
MAX_SCAN_BYTES = 512 * 1024  # bytes for bounded full-file scan

_SENTINEL = "ALL_TESTS_PASSED"
_PASS_REGEX = re.compile(r"\bPASS\b")


@dataclass(frozen=True)
class RunResult:
    rc: int
    passed: bool
    validator_used: str  # run_tests|sentinel|unknown
    reason: str
    t_started: float
    t_finished: float
    stdout_path: Path
    stderr_path: Path


def _allowlist_env() -> dict[str, str]:
    native_build_variables = {"LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH"}
    system_variables = {"PATH", "HOME", "USERPROFILE", "TEMP", "TMP"}
    prefixes = ("MUSA_", "CUDA_", "TORCH_", "TRITON_", "LANG", "LC_")
    allowed: dict[str, str] = {}
    for key, value in os.environ.items():
        if key == "PYTHONPATH":
            directories = []
            for part in filter(None, value.split(os.pathsep)):
                try:
                    directory = os.path.abspath(part)
                    if os.path.isdir(directory):
                        directories.append(directory)
                except Exception:
                    continue
            if directories:
                allowed[key] = os.pathsep.join(directories)
        elif key in system_variables or key in native_build_variables or key.startswith(prefixes):
            allowed[key] = value

    allowed["PYTHONHASHSEED"] = "0"
    for library in ("OMP", "MKL", "OPENBLAS"):
        allowed.setdefault(f"{library}_NUM_THREADS", "1")
    return allowed


def _terminate_subprocess(process: subprocess.Popen) -> int:
    try:
        signal_process_group(process.pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        return process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            signal_process_group(process.pid, signal.SIGKILL)
        except OSError:
            pass
        return process.wait(timeout=1.0)


def _run_candidate(
    run_dir: Path,
    argv: list[str],
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    t_started: float,
    timeout_s: float,
    cancel_event: threading.Event | None,
) -> tuple[int, float]:
    """Run a candidate in a child interpreter and record when it stops."""
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            argv,
            cwd=str(run_dir),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            env=env,
        )
        try:
            while True:
                try:
                    rc = process.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    cancelled = cancel_event is not None and cancel_event.is_set()
                    if cancelled or time.time() - t_started > timeout_s:
                        rc = _terminate_subprocess(process)
                        break
        finally:
            t_finished = record_completion(run_dir)
    return rc, t_finished


def _new_attempt_directory(run_root: Path) -> Path:
    timestamp = int(time.time() * 1000)
    suffix = random.randint(0, 9999)
    run_dir = run_root / f"attempt_{timestamp}_{os.getpid()}_{suffix:04d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _classify_output(rc: int, stdout_path: Path) -> tuple[str, str]:
    output, truncated = read_text_prefix(stdout_path, MAX_SCAN_BYTES)
    if rc:
        return "unknown", f"nonzero exit code: {rc}"
    if _PASS_REGEX.search(output):
        return "run_tests", "run_tests printed PASS and exited 0"
    if _SENTINEL in output:
        return "sentinel", "sentinel ALL_TESTS_PASSED found and exited 0"
    detail = " (scan_truncated=true)" if truncated else ""
    return "unknown", f"rc==0 but neither PASS nor sentinel found{detail}"


def _execute_prepared_candidate(
    run_dir: Path,
    entrypoint: str,
    timeout_s: int,
    isolated: bool,
    deny_network: bool,
    cancel_event: threading.Event | None,
) -> RunResult:
    if deny_network:
        write_network_guard(run_dir)

    stdout_path = run_dir / "stdout.txt"
    stderr_path = run_dir / "stderr.txt"
    argv = [sys.executable, "-u"]
    if isolated and not deny_network:
        argv.append("-I")
    argv.append(entrypoint)
    env = _allowlist_env()

    t_started = time.time()
    (run_dir / "EXEC_STARTED").write_text(str(t_started), encoding="utf-8")
    process_args = (
        run_dir, argv, env, stdout_path, stderr_path, t_started, timeout_s, cancel_event,
    )
    if os.getenv("FUSER_COMPOSE_USE_SYS_EXECUTABLE", "1") == "1":
        rc, t_finished = _run_candidate(*process_args)
    else:
        rc, t_finished = _run_candidate_multiprocess(entrypoint, *process_args)

    validator, reason = _classify_output(rc, stdout_path)
    return RunResult(
        rc=rc,
        passed=validator != "unknown",
        validator_used=validator,
        reason=reason,
        t_started=t_started,
        t_finished=t_finished,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )


def run_candidate(
    artifacts_code_path: Path,
    run_root: Path,
    timeout_s: int,
    isolated: bool,
    deny_network: bool,
    cancel_event: threading.Event | None = None,
) -> RunResult:
    """Copy a single-file candidate into a fresh attempt directory and run it."""
    run_dir = _new_attempt_directory(run_root)
    # PyTorch imports pdb, which expects Python's standard library code module.
    entrypoint = "candidate_main.py"
    if not stat.S_ISREG(artifacts_code_path.lstat().st_mode):
        raise ValueError("artifacts_code_path must be a regular file (no symlink)")
    shutil.copy2(artifacts_code_path, run_dir / entrypoint)
    return _execute_prepared_candidate(
        run_dir, entrypoint, timeout_s, isolated, deny_network, cancel_event,
    )


def run_bundle_candidate(
    bundle: KernelBundle | Mapping[str, str],
    run_root: Path,
    timeout_s: int,
    isolated: bool,
    deny_network: bool,
    entrypoint: str = "kernel.py",
    cancel_event: threading.Event | None = None,
) -> RunResult:
    """Write a validated multi-file candidate into a fresh attempt directory and run it."""
    payload = bundle if isinstance(bundle, KernelBundle) else KernelBundle(bundle)
    if entrypoint not in payload.files:
        raise ValueError(f"Bundle is missing entrypoint {entrypoint!r}")
    run_dir = _new_attempt_directory(run_root)
    write_bundle_files(payload, run_dir)
    return _execute_prepared_candidate(
        run_dir, entrypoint, timeout_s, isolated, deny_network, cancel_event,
    )
