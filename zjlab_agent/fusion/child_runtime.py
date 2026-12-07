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

"""Prepare the child environment and entrypoint for Fusion candidates."""

from __future__ import annotations

import os
import sys
from contextlib import ExitStack, suppress
from io import TextIOWrapper
from pathlib import Path
from typing import BinaryIO, TextIO


_NETWORK_GUARD = """import socket
def _block(*a, **k):
    raise RuntimeError('network disabled')
class _Blocked(socket.socket):
    def connect(self, *a, **k):
        _block()
    def connect_ex(self, *a, **k):
        _block()
socket.socket = _Blocked
socket.create_connection = _block
"""


def write_network_guard(directory: Path) -> None:
    guard = directory / "sitecustomize.py"
    guard.write_text(_NETWORK_GUARD, encoding="utf-8")


def _redirect_stream(stream: TextIO, destination: BinaryIO, descriptor: int) -> TextIO:
    os.dup2(destination.fileno(), descriptor)
    with suppress(AttributeError, OSError):
        if stream.fileno() == descriptor:
            return stream
    return TextIOWrapper(
        os.fdopen(descriptor, "wb", closefd=False),
        encoding=getattr(stream, "encoding", None),
        errors=getattr(stream, "errors", None),
        line_buffering=getattr(stream, "line_buffering", False),
        write_through=getattr(stream, "write_through", False),
    )


def execute_candidate(
    entrypoint: str,
    directory: Path,
    command: list[str],
    environment: dict[str, str],
    stdout: Path,
    stderr: Path,
) -> None:
    """Run the entrypoint in the prepared multiprocessing child."""
    os.setpgrp()
    with ExitStack() as streams:
        output = streams.enter_context(stdout.open("wb"))
        errors = streams.enter_context(stderr.open("wb"))
        os.chdir(directory)
        os.environ.clear()
        os.environ.update(environment)
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = _redirect_stream(sys.stdout, output, 1)
        sys.stderr = _redirect_stream(sys.stderr, errors, 2)

        guard = directory / "sitecustomize.py"
        if guard.exists():
            exec(compile(guard.read_text(), str(guard), "exec"), {})

        sys.argv = command[command.index(entrypoint):] if entrypoint in command else [entrypoint]
        sys.path.insert(0, str(directory))
        source = Path(entrypoint).read_text()
        namespace = {"__name__": "__main__", "__file__": str(directory / entrypoint), "__package__": None}
        exec(compile(source, entrypoint, "exec"), namespace)
