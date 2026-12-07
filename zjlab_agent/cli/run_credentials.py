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

"""Scope console credentials while workers inherit the process environment."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

_run_lock = RLock()


@contextmanager
def credential_environment(variable: str, supplied: str | None) -> Iterator[str | None]:
    """Expose the effective key until the run and its worker creation finish."""
    with _run_lock:
        if not variable:
            yield None
            return

        previous = os.environ.get(variable)
        override = supplied.strip() if supplied else ""
        if not override:
            yield previous
            return

        os.environ[variable] = override
        try:
            yield override
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
