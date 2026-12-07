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

"""Configure artifact logs without sharing handlers between runs."""

import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tempfile import NamedTemporaryFile


_FILE_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def timestamped_log_file(directory: Path, prefix: str) -> Path:
    """Reserve the usual filename and handle starts within the same second."""
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{prefix}_{timestamp}"
    path = directory / f"{stem}.log"
    try:
        path.touch(exist_ok=False)
    except FileExistsError:
        with NamedTemporaryFile(dir=directory, prefix=f"{stem}_", suffix=".log", delete=False) as file:
            return Path(file.name)
    return path


def run_logger(
    name: str,
    log_file: Path,
    *,
    level: int = logging.INFO,
    console_format: str | None = None,
    stream=None,
    file_format: str = _FILE_FORMAT,
    rotation: tuple[int, int] | None = None,
) -> logging.Logger:
    """Use a private logger with the familiar name in emitted records."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger(name, level)
    logger.parent = logging.getLogger()
    if rotation is None:
        artifact = logging.FileHandler(log_file, encoding="utf-8")
    else:
        max_bytes, backups = rotation
        artifact = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    artifact.setFormatter(logging.Formatter(file_format))
    logger.addHandler(artifact)
    if console_format is not None:
        console = logging.StreamHandler(stream)
        console.setFormatter(logging.Formatter(console_format))
        logger.addHandler(console)
    return logger


def timed_run_logger(
    name: str, directory: Path, prefix: str, *, level: int = logging.INFO,
) -> logging.Logger:
    """Write a timestamped artifact and mirror its records to the console."""
    return run_logger(
        name, timestamped_log_file(directory, prefix),
        level=level, console_format=_FILE_FORMAT,
    )


def close_run_files(logger: logging.Logger) -> None:
    """Close private file streams while allowing a later run to reopen them."""
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.close()
