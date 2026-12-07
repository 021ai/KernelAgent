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

"""Write generated kernel source and optional model diagnostics."""

from logging import Logger
from pathlib import Path
from shutil import copy, copy2

from .bundles import extract_kernel_bundle, write_bundle_files


def stage_problem_source(origin: Path, workspace: Path, *, preserve_metadata: bool = False) -> None:
    """Put a reference implementation at the import path expected by worker scripts."""
    operation = copy2 if preserve_metadata else copy
    operation(origin, workspace / "problem.py")


def write_kernel_source(path: Path, source: str, logger: Logger | None = None) -> Path:
    bundle = extract_kernel_bundle(source)
    if bundle is None:
        path.write_text(source, encoding="utf-8")
        entrypoint = path
    else:
        write_bundle_files(bundle, path.parent)
        entrypoint = path.parent / "kernel.py"
    if logger:
        logger.debug("Wrote kernel to %s", path)
    return entrypoint


def save_debug_text(path: Path, text: str, logger: Logger | None = None) -> None:
    try:
        path.write_text(text)
        if logger:
            logger.debug("Saved debug file: %s", path)
    except Exception as error:
        if logger:
            logger.warning("Failed to save debug file %s: %s", path, error)
