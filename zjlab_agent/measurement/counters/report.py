# Copyright (c) Meta Platforms, Inc. and affiliates.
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

"""Performance report records and publication shared by both profilers."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Generic, TypeVar

from pandas import DataFrame


DEFAULT_PROFILE_RETRIES = 2


@dataclass
class ProfileMetadata:
    kernel_file: str
    problem_file: str
    round_num: int
    timestamp: str


Metadata = TypeVar("Metadata", bound=ProfileMetadata)


@dataclass
class ProfileReport(Generic[Metadata]):
    metrics_df: DataFrame
    metrics: dict[str, Any]
    metadata: Metadata

    def to_dict(self) -> dict[str, Any]:
        return dict(metrics=self.metrics, metadata=asdict(self.metadata))

    def to_json(self) -> str:
        return encode_profile_json(self.to_dict())

    def save(self, path: Path) -> None:
        publish_text(path, self.to_json())


def encode_profile_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)


def publish_text(path: Path, content: str) -> None:
    """Publish a complete report while retaining a previous snapshot on failure."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def query_profiler_version(binary: str) -> str:
    completed = subprocess.run(
        [binary, "--version"], capture_output=True, text=True, timeout=5,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


@contextmanager
def profiling_slot(semaphore: Any | None, timeout: int) -> Iterator[bool]:
    acquired = semaphore is None or semaphore.acquire(timeout=timeout)
    try:
        yield acquired
    finally:
        if acquired and semaphore is not None:
            semaphore.release()
