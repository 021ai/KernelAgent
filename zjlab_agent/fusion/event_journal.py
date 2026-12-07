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
"""Persist fusion stream events in batches without buffering the entire reply."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class StreamDelta:
    ts: float
    kind: str
    data: dict[str, Any]


class EventJournal:
    def __init__(self, path: Path):
        self.path = path
        self._pending: list[bytes] = []
        self._size = 0
        self._last_write = time.monotonic()
        self._lock = threading.Lock()

    def append(self, event: StreamDelta) -> None:
        line = (json.dumps(asdict(event), ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self._pending.append(line)
            self._size += len(line)

    def _write_locked(self) -> None:
        if self._pending:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as stream:
                stream.writelines(self._pending)
            self._pending.clear()
            self._size = 0
            self._last_write = time.monotonic()

    def _poll(self, stop: threading.Event) -> None:
        while not stop.wait(0.025):
            with self._lock:
                if self._size >= 8192 or time.monotonic() - self._last_write >= 0.05:
                    self._write_locked()

    @contextmanager
    def active(self) -> Iterator[None]:
        stop = threading.Event()
        thread = threading.Thread(target=self._poll, args=(stop,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1)
            with self._lock:
                self._write_locked()
