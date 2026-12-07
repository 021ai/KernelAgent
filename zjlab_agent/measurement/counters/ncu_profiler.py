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

"""
NCU Profiling Module for Triton Kernels

This module wraps three tasks:
1) Collect core metrics for Triton kernels with Nsight Compute into CSV (`profile_triton_kernel`).
2) Extract and clean those metrics into a DataFrame from the CSV (`load_ncu_metrics`).
3) Convert the metrics table into a string suitable for inclusion in an LLM prompt (`metrics_to_prompt`).


"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional


from zjlab_agent.measurement.counters.metric_table import (
    METRIC_COLUMNS as METRIC_COLUMNS,
    METRICS as METRICS,
    MetricSelectionPolicy as MetricSelectionPolicy,
    _apply_selection_policy as _apply_selection_policy,
    _filter_by_kernel_names as _filter_by_kernel_names,
    load_ncu_metrics as load_ncu_metrics,
    metrics_to_prompt as metrics_to_prompt,
)


_NCU_FLAGS = (
    "--csv",
    "--page=raw",
    "--kernel-name-base=demangled",
    "--target-processes=all",
    "--replay-mode=kernel",
    "--profile-from-start=on",
)
_SUDO_ENV = (
    "PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
    "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
)
_PERMISSION_MESSAGES = (
    "permission", "err_nvgpuctrperm", "profiling permissions", "requires root", "access denied",
)


def _run_ncu(command: list[str], workdir: Path, timeout: int, use_sudo: bool) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
        "TRITON_CACHE_DIR": str(workdir / ".triton_cache"),
    }
    completed = subprocess.run(
        command, cwd=str(workdir), env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    if completed.returncode == 0:
        return
    error = completed.stderr or completed.stdout
    if not use_sudo and any(marker in error.lower() for marker in _PERMISSION_MESSAGES):
        raise RuntimeError(
            "NCU requires elevated permissions on this system.\n"
            "Options to resolve:\n"
            "  1. Rerun with use_sudo=True\n"
            "  2. Set environment variable: KERNELAGENT_NCU_USE_SUDO=1\n"
            "  3. Configure driver permissions: "
            f"Original error:\n{error[:500]}"
        )
    raise RuntimeError(
        f"NCU profiling failed with return code {completed.returncode}:\n{error[:500]}"
    )


def profile_triton_kernel(
    benchmark_script: Path,
    workdir: Path,
    out_csv: str = "ncu_output.csv",
    python_executable: Optional[str] = None,
    ncu_bin: Optional[str] = None,
    launch_count: int = 20,
    launch_skip: int = 10,
    timeout: int = 360,
    use_sudo: bool = False,
) -> Path:
    """Capture one fresh Nsight report and publish it under the requested name."""
    binary = (shutil.which("ncu") or "/usr/local/cuda/bin/ncu") if ncu_bin is None else ncu_bin
    if not Path(binary).exists():
        raise FileNotFoundError(f"NCU binary not found: {binary}")
    benchmark = benchmark_script.resolve()
    if not benchmark.exists():
        raise FileNotFoundError(f"Benchmark script not found: {benchmark}")

    python = (
        os.getenv("KERNEL_PROFILER_PYTHON") or sys.executable
        if python_executable is None else python_executable
    )
    use_sudo = use_sudo or os.getenv("KERNELAGENT_NCU_USE_SUDO", "0") == "1"
    prefix = ["sudo", "-E", f"--preserve-env={','.join(_SUDO_ENV)}"] if use_sudo else []
    csv_path = (workdir / out_csv).resolve()
    try:
        with TemporaryDirectory(prefix=".ncu-", dir=csv_path.parent) as temporary:
            report = Path(temporary) / csv_path.name
            command = [
                *prefix, binary, *_NCU_FLAGS, f"--log-file={report}", f"--metrics={METRICS}",
                f"--launch-skip={launch_skip}", f"--launch-count={launch_count}",
                python, str(benchmark),
            ]
            print("[NCU] Running profiling...")
            print(f"[NCU] Benchmark: {benchmark.name}")
            print(f"[NCU] Output: {csv_path}")
            print(f"[NCU] Using sudo: {use_sudo}")
            print(f"[NCU] Command: {' '.join(command[:10])}... (truncated)")
            _run_ncu(command, workdir, timeout, use_sudo)
            try:
                size = report.stat().st_size
            except FileNotFoundError:
                raise RuntimeError(f"NCU profiling failed: NCU did not create output CSV: {csv_path}") from None
            if size < 100:
                raise RuntimeError(f"NCU CSV file is too small ({size} bytes), likely empty")
            report.replace(csv_path)
    except (subprocess.TimeoutExpired, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"NCU profiling failed: {exc}") from exc

    print("[NCU] ✓ Profiling completed successfully")
    print(f"[NCU] ✓ CSV written: {csv_path} ({size} bytes)")
    return csv_path


if __name__ == "__main__":
    print("ncu_profiler module loaded.")
    print("Import its functions in your scripts:")
    print(
        "  from zjlab_agent.measurement.counters.ncu_profiler import profile_triton_kernel, load_ncu_metrics, metrics_to_prompt"
    )
