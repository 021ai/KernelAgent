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


"""Track the runtime and utilization leaders independently across rounds."""

from dataclasses import dataclass
from logging import Logger


@dataclass(frozen=True)
class KernelMeasurement:
    source: str
    time_ms: float
    sol: float


@dataclass(frozen=True)
class CandidateSelection:
    current: str
    runtime: KernelMeasurement
    utilization: KernelMeasurement

    @classmethod
    def start(cls, source: str, time_ms: float, sol: float) -> "CandidateSelection":
        baseline = KernelMeasurement(source, time_ms, sol)
        return cls(source, baseline, baseline)

    def consider(
        self, candidate: KernelMeasurement, *, round_num: int, logger: Logger,
        divergence_threshold: float, allow_runtime_improvement: bool | None,
    ) -> "CandidateSelection":
        runtime, utilization = self.runtime, self.utilization
        before, after = runtime.time_ms, candidate.time_ms
        gain = after < before and allow_runtime_improvement is not False
        sol_gain = candidate.sol > utilization.sol
        if gain:
            speedup = before / after
            improvement = (before - after) / before * 100
            logger.info(
                f"[{round_num}] 🎉 NEW BEST RUNTIME! {after:.4f} ms "
                f"(speedup: {speedup:.2f}x, improvement: {improvement:.1f}%)"
            )
            if candidate.sol > 0:
                logger.info(f"[{round_num}] 📊 SOL: {candidate.sol:.1f}%")

        if sol_gain:
            logger.info(f"[{round_num}] 📈 NEW BEST SOL! {utilization.sol:.1f}% → {candidate.sol:.1f}%")
            logger.info(f"[{round_num}]    Runtime: {after:.4f} ms (best runtime: {before:.4f} ms)")

        divergence = (after - before) / before * 100 if before > 0 else 0
        diverged = divergence > divergence_threshold
        if diverged:
            logger.warning(
                f"[{round_num}] ⚠️ Excessive divergence ({divergence:.1f}%), "
                "reverting to best runtime kernel"
            )
        elif after >= before and candidate.sol <= utilization.sol:
            logger.info(f"[{round_num}] No improvement: {after:.4f} ms vs best {before:.4f} ms")
            if candidate.sol > 0:
                logger.info(f"[{round_num}] SOL: {candidate.sol:.1f}% (best: {utilization.sol:.1f}%)")

        next_source = runtime.source if diverged or allow_runtime_improvement is False else candidate.source
        return CandidateSelection(
            next_source, candidate if gain else runtime, candidate if sol_gain else utilization,
        )
