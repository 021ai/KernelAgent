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

"""Run CUDA reference and candidate measurements for optimization sessions."""

from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any

from zjlab_agent.measurement.benchmark.device_events import DEFAULT_REPEAT, DEFAULT_WARMUP, TimingBudget

from .interfaces import KernelBenchmarker


@dataclass(eq=False, repr=False)
class NvidiaBenchmarker(KernelBenchmarker):
    """Benchmarks kernels and baselines using CUDA events / ``triton.testing``."""

    log_dir: Path
    logger: Logger
    benchmark_lock: Any
    warmup: int = DEFAULT_WARMUP
    repeat: int = DEFAULT_REPEAT

    @property
    def artifacts_dir(self) -> Path:
        return self.log_dir / "artifacts"

    def _new_benchmark(self):
        from zjlab_agent.measurement.benchmark.benchmark import create_cuda_benchmarker

        return create_cuda_benchmarker(
            self.logger, self.artifacts_dir, self.benchmark_lock,
            worker_id=-1, timing=TimingBudget(self.warmup, self.repeat),
        )

    @staticmethod
    def _write_source(path: Path, source: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def _record_kernel_measurement(self, result: dict[str, Any]) -> float:
        self.last_case_measurements = result.get("case_measurements", [])
        self.last_samples_ms = result.get("samples_ms", [])
        return self._reported_time(result, "Initial kernel time")

    def _reported_time(self, result: dict[str, Any], label: str) -> float:
        measured = result.get("time_ms", float("inf"))
        if measured != float("inf"):
            self.logger.info("%s: %.4fms", label, measured)
        return measured

    def benchmark_kernel(self, kernel_code: str, problem_file: Path) -> float:
        benchmarker = self._new_benchmark()
        artifact = self._write_source(self.artifacts_dir / "initial_kernel.py", kernel_code)
        return self._record_kernel_measurement(benchmarker.benchmark_kernel(artifact, problem_file))

    def benchmark_kernel_samples(self, kernel_code: str, problem_file: Path) -> list[float]:
        self.benchmark_kernel(kernel_code, problem_file)
        return self.last_samples_ms

    def benchmark_pair(self, parent, candidate, problem_file):
        paths = [
            self._write_source(self.log_dir / "paired_artifacts" / role / "kernel.py", source)
            for role, source in (("parent", parent), ("candidate", candidate))
        ]
        before, after = self._new_benchmark().benchmark_pair(*paths, problem_file)
        self.last_case_measurements = after.get("case_measurements", [])
        return before, after

    def benchmark_reference(self, problem_file: Path) -> float:
        return self._reported_time(
            self._new_benchmark().benchmark_pytorch(problem_file), "PyTorch baseline",
        )

    def benchmark_reference_compiled(self, problem_file: Path) -> float:
        return self._reported_time(
            self._new_benchmark().benchmark_pytorch_compile(problem_file),
            "PyTorch compile baseline",
        )
