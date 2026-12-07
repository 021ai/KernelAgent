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

"""Measure callable work using a device runtime's event pair."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import ArgumentParser

DEFAULT_WARMUP = 25
DEFAULT_REPEAT = 100


def add_timing_arguments(parser: "ArgumentParser") -> None:
    for name, default in (("warmup", DEFAULT_WARMUP), ("repeat", DEFAULT_REPEAT)):
        parser.add_argument(f"--{name}", type=int, default=default)


@dataclass(eq=False, repr=False)
class TimingBudget:
    """Parameters shared by direct and subprocess timing."""

    warmup: int
    repeat: int

    def timing_arguments(self) -> dict[str, int]:
        return {"warmup": self.warmup, "repeat": self.repeat}

    def timing_flags(self) -> list[str]:
        return [flag for name, count in self.timing_arguments().items()
                for flag in (f"--{name}", str(count))]


def warm_up_workload(invoke: Callable[[], Any], iterations: int) -> None:
    for _ in range(iterations):
        invoke()


def measure_event_window(
    invoke: Callable[[], Any],
    event: Callable[..., Any],
    synchronize: Callable[[], None],
    repeat: int,
    *,
    prepare: Callable[[], None] | None = None,
) -> float:
    start, end = event(enable_timing=True), event(enable_timing=True)
    if prepare is not None:
        prepare()
    start.record()
    for _ in range(repeat):
        invoke()
    end.record()
    synchronize()
    return start.elapsed_time(end) / repeat


def measure_event_windows(
    invoke: Callable[[], Any], runtime: Any, warmup: int, repeat: int, windows: int = 3
) -> list[float]:
    warm_up_workload(invoke, warmup)
    runtime.synchronize()
    return [
        measure_event_window(invoke, runtime.Event, runtime.synchronize, repeat)
        for _ in range(windows)
    ]
