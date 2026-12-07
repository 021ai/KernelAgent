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


"""Project measured optimization results to logs and the worker result contract."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from zjlab_agent.optimization.execution.candidate_selection import KernelMeasurement


@dataclass(frozen=True)
class RunMeasurements:
    runtime: KernelMeasurement
    utilization: KernelMeasurement
    baseline_ms: float
    reference_ms: float | None

    @property
    def speedup(self) -> float:
        return self.baseline_ms / self.runtime.time_ms

    @property
    def separate_utilization_leader(self) -> bool:
        return self.utilization.source != self.runtime.source

    def messages(self, early_stop: str) -> Iterator[str]:
        rule = "=" * 80
        yield ""
        yield rule
        yield "OPTIMIZATION COMPLETE"
        if early_stop:
            yield f"   (Early termination: {early_stop})"
        yield rule
        time = self.runtime.time_ms
        speedup = self.speedup
        improvement = (self.baseline_ms - time) / self.baseline_ms * 100
        yield "📊 Final Results - BEST BY RUNTIME:"
        yield f"   Time: {time:.4f} ms"
        yield f"   SOL:  {self.runtime.sol:.1f}%"
        yield f"   Baseline time: {self.baseline_ms:.4f} ms"
        yield f"   Speedup vs baseline: {speedup:.2f}x"

        if self.separate_utilization_leader:
            yield ""
            yield "📈 BEST BY SOL (different kernel):"
            yield f"   Time: {self.utilization.time_ms:.4f} ms"
            yield f"   SOL:  {self.utilization.sol:.1f}%"

        if self.reference_ms and self.reference_ms != float("inf"):
            yield f"   PyTorch baseline: {self.reference_ms:.4f} ms"
            yield f"   Speedup vs PyTorch: {self.reference_ms / time:.2f}x"

        yield f"   Improvement: {improvement:.1f}%"

    def metrics(self, *, rounds: int, ptx_hash: str | None) -> dict[str, Any]:
        metrics = {
            "baseline_time_ms": self.baseline_ms,
            "best_time_ms": self.runtime.time_ms,
            "best_runtime_sol_pct": self.runtime.sol,
            "best_ptx_hash": ptx_hash,
            "speedup": self.speedup,
            "rounds": rounds,
        }
        if self.separate_utilization_leader:
            metrics.update(
                best_sol_time_ms=self.utilization.time_ms,
                best_sol_sol_pct=self.utilization.sol,
            )
        return metrics
