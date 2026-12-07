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

"""Run legacy verification scripts in independent spawned interpreters."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

_TEST_TIMEOUT_SECONDS = 30
_TERMINATION_GRACE_SECONDS = 5


def _execute_script(path: Path, workdir: Path, result_path: Path) -> None:
    with StringIO() as stdout, StringIO() as stderr:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            success = False
            prefix = suffix = ""
            try:
                directory = str(workdir)
                os.chdir(directory)
                if directory not in sys.path:
                    sys.path.insert(0, directory)
                exec(path.read_text(), {"__name__": "__main__", "__file__": str(path)})
                prefix = "Test misformatted; did not call sys.exit(#) "
            except SystemExit as exc:
                success = exc.code == 0 or exc.code is None
                if not success:
                    prefix = f"Test exited with code {exc.code} "
            except BaseException:
                suffix = traceback.format_exc()
        with result_path.open("w", encoding="utf-8") as reply:
            json.dump([success, stdout.getvalue(), prefix + stderr.getvalue() + suffix], reply)


def _stop_process(process: mp.Process) -> None:
    process.terminate()
    process.join(_TERMINATION_GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join()


def _run_script(
    path: Path, workdir: Path, logger: logging.Logger,
) -> tuple[bool, str, str]:
    context = mp.get_context("spawn")
    # A file-backed reply lets the child finish even when the captured output
    # exceeds the amount of data a multiprocessing pipe can buffer.
    with TemporaryDirectory(prefix="kernel-test-") as directory:
        result_path = Path(directory) / "result.json"
        process = context.Process(target=_execute_script, args=(path, workdir, result_path))
        process.start()
        try:
            process.join(_TEST_TIMEOUT_SECONDS)
            if process.is_alive():
                _stop_process(process)
                logger.error("Test %s timed out", path.name)
                return False, "", f"Test {path.name} timed out after {_TEST_TIMEOUT_SECONDS} seconds"
            exit_code = process.exitcode
        finally:
            if process.is_alive():
                _stop_process(process)
            process.close()

        try:
            with result_path.open(encoding="utf-8") as reply:
                success, stdout, stderr = json.load(reply)
        except (OSError, ValueError):
            error = f"Test {path.name} ended without result. Exit code: {exit_code}."
            logger.error(error)
            return False, "", error

    if success:
        logger.info("Test %s passed", path.name)
    else:
        logger.error(
            "Test %s failed. Exit code: %s, stdout: %s, stderr: %s",
            path.name, exit_code, stdout[:500], stderr[:500],
        )
    return success, stdout, stderr


def run_test_scripts(
    logger: logging.Logger, workdir: Path, test_files: list[Path],
) -> tuple[bool, str, str]:
    """Run existing test scripts in order and stop at the first failure."""
    result = True, "", ""
    for path in test_files:
        if path.exists():
            result = _run_script(path, workdir, logger)
            if not result[0]:
                break
    return result
