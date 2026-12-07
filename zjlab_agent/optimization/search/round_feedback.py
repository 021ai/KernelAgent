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

"""Worker feedback consumed by the optimization session and search policies."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from logging import Logger
from typing import Any

from zjlab_agent.optimization.round_contracts import WorkerOutcome


def successful_workers(results: Iterable[WorkerOutcome]) -> Iterator[WorkerOutcome]:
    for result in results:
        if result.get("success"):
            yield result


def log_round_winner(logger: Logger, round_num: int, results: Iterable[WorkerOutcome]) -> None:
    best = min(successful_workers(results), key=lambda row: row.get("time_ms", float("inf")), default=None)
    if best is None:
        logger.info(f"Round {round_num}: no successful workers")
        return
    logger.info(
        f"Round {round_num} best: worker {best['worker_id']} at {best['time_ms']:.4f} ms"
    )


def collect_worker_feedback(
    results: Sequence[WorkerOutcome], attempts: list[dict], reflections: list[dict], logger: Logger
) -> None:
    attempts.extend(result["attempt"] for result in results if result.get("attempt"))
    reflections.extend(result["reflexion"] for result in results if result.get("reflexion"))
    for result in results:
        if result.get("success") or not result.get("error"):
            continue
        logger.error(f"Worker {result.get('worker_id')} failed: {result.get('error')}")
        if trace := result.get("traceback"):
            logger.debug(f"Traceback:\n{trace}")


@dataclass
class ImprovementProfile:
    """Keep the profile of the fastest measured improvement or the initial profile."""

    time_ms: float
    profile: dict[str, Any] | None = None

    def observe(self, results: Iterable[WorkerOutcome], initial_profile: dict[str, Any] | None) -> None:
        if self.profile is None and initial_profile and not initial_profile.get("profile_failed"):
            self.profile = initial_profile
        for result in successful_workers(results):
            attempt = result.get("attempt") or {}
            elapsed = attempt.get("time_after_ms")
            if (
                attempt.get("is_improvement")
                and isinstance(elapsed, (int, float))
                and elapsed < self.time_ms
            ):
                self.time_ms = elapsed
                self.profile = {
                    "bottleneck": attempt.get("bottleneck_category"),
                    "compute_sol_pct": attempt.get("compute_sol_pct"),
                    "memory_sol_pct": attempt.get("memory_sol_pct"),
                }
