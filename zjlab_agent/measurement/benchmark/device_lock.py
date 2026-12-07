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

"""Hold the device lock across each measurement or paired schedule."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import local


class DeviceBenchmarkLock:
    def __init__(self, lock, logger=None, worker_id: int | None = None):
        self._lock = lock
        self._logger = logger
        self._worker_id = worker_id
        self._ownership = local()

    @property
    def held_here(self) -> bool:
        return getattr(self._ownership, "held", False)

    @contextmanager
    def hold(self, *, strict_release: bool = False) -> Iterator[None]:
        if self.held_here:
            yield
            return

        logger = self._logger
        if logger is not None:
            logger.info("⏳ Waiting for benchmark lock (worker %s)...", self._worker_id)
        self._lock.acquire()
        self._ownership.held = True
        try:
            if logger is not None:
                logger.info("🔓 Acquired benchmark lock (worker %s)", self._worker_id)
            yield
        finally:
            self._ownership.held = False
            try:
                self._lock.release()
                if logger is not None:
                    logger.info("🔒 Released benchmark lock (worker %s)", self._worker_id)
            except Exception as error:
                if strict_release:
                    raise
                if logger is not None:
                    logger.warning("Failed to release benchmark lock: %s", error)
