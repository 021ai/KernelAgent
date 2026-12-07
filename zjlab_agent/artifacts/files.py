#!/usr/bin/env python3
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
"""Read candidate outputs and publish archive downloads."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
from typing import Any


class DataclassSnapshot:
    """Export a detached snapshot of a report or a projection of its fields."""

    def to_dict(self, *, only: Iterable[str] | None = None) -> dict[str, Any]:
        payload = asdict(self)
        return payload if only is None else {name: payload[name] for name in only}


def write_json_snapshot(
    target: Path, value: Any, *, default: Callable[[Any], Any] | None = None,
) -> None:
    """Publish a complete JSON snapshot beside the existing artifact."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as scratch:
        pending = Path(scratch) / target.name
        with pending.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, default=default)
        pending.replace(target)


def read_source_preview(path: Path) -> str | OSError:
    """Read source or preserve an I/O failure for the caller's display policy."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        return error


def read_optional_source(path: Path | None) -> str:
    """Return empty preview content when there is no readable source."""
    if path is None:
        return ""
    preview = read_source_preview(path)
    return preview if isinstance(preview, str) else ""


def read_text_prefix(path: Path, limit: int) -> tuple[str, bool]:
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except FileNotFoundError:
        return "", False
    return data[:limit].decode("utf-8", errors="replace"), len(data) > limit


def read_text_tail(path: Path, limit: int = 20_000) -> str:
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - limit))
            return stream.read(limit).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def read_winner_code(artifact: Path) -> str:
    if not artifact.is_file():
        return ""
    with tarfile.open(artifact, "r:gz") as archive:
        try:
            stream = archive.extractfile("code.py")
        except KeyError:
            return ""
        if stream is not None:
            with stream:
                return stream.read().decode("utf-8")
    return ""


@contextmanager
def _zip_output(target: Path) -> Iterator[tuple[ZipFile, Path]]:
    with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as scratch:
        temporary = Path(scratch.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as output:
            yield output, temporary
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def zip_from_tar(artifact: Path, target: Path) -> Path | None:
    if not artifact.is_file():
        return None
    with tarfile.open(artifact, "r:gz") as source, _zip_output(target) as (output, _):
        for member in source:
            name = PurePosixPath(member.name)
            if (
                not member.isfile() or not name.parts or name.is_absolute() or ".." in name.parts
                or "\\" in member.name or ":" in name.parts[0]
            ):
                continue
            stream = source.extractfile(member)
            if stream is not None:
                with stream, output.open(member.name, "w", force_zip64=True) as destination:
                    shutil.copyfileobj(stream, destination)
    return target


def zip_from_directory(source: Path, target: Path) -> Path:
    destination = target.resolve()
    with _zip_output(target) as (output, temporary):
        for directory, _, files in os.walk(source):
            for filename in files:
                path = Path(directory) / filename
                if path.resolve() in {destination, temporary.resolve()}:
                    continue
                output.write(path, arcname=path.relative_to(source))
    return target
