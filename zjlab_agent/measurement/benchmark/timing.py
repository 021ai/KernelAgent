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

"""Timing APIs for the CUDA/Triton paths and legacy workload imports.

Based on benchmark utilities inspired by KernelBench timing.py.
"""

from functools import partial
from typing import Any, Callable, Optional

import numpy as np
import torch

from zjlab_agent.measurement.benchmark.device_events import DEFAULT_REPEAT, DEFAULT_WARMUP, measure_event_window, warm_up_workload
from zjlab_agent.measurement.benchmark.workload import (
    CompilationError as CompilationError,
    import_module as import_module,
    load_kernel_function as load_kernel_function,
    load_problem_interface as load_problem_interface,
    prepare_inputs as prepare_inputs,
    prepare_pytorch_model as prepare_pytorch_model,
)


_CACHE_SWEEP_WORDS = (256 * 1024 * 1024) // 8


def clear_l2_cache(device: torch.device | str = "cuda") -> None:
    """Clear L2 cache by thrashing with a large tensor.

    This ensures we measure cold cache performance, which is more representative
    of real-world scenarios where data isn't already cached.

    Reference: KernelBench timing.py
    L2 cache sizes: A100=40MB, H100=50MB, H200=90MB, RTX4090=72MB, L40S=48MB
    We overwrite >256MB to fully thrash L2 cache.

    Args:
        device: CUDA device to use
    """
    allocation = torch.empty(_CACHE_SWEEP_WORDS, dtype=torch.int64, device=device)
    allocation.fill_(42)


def time_with_cuda_events(
    kernel_fn: Callable,
    args: list[Any],
    num_warmup: int = 3,
    num_trials: int = 10,
    clear_cache: bool = True,
    discard_first: int = 0,
    verbose: bool = False,
    device: Optional[torch.device | str] = None,
) -> list[float]:
    """Time a CUDA kernel using CUDA events for accurate device-side timing.

    This measures actual GPU execution time without host-side overhead.
    Each trial clears L2 cache to measure cold-cache performance.

    Args:
        kernel_fn: Function to time
        args: Arguments to pass to kernel_fn
        num_warmup: Number of warmup iterations
        num_trials: Number of timing trials
        clear_cache: Whether to clear L2 cache between trials
        discard_first: Number of initial trials to discard
        verbose: Print per-trial timing info
        device: CUDA device to use (None = current device)

    Returns:
        List of elapsed times in milliseconds (length = num_trials)
    """
    if device is None:
        device = torch.cuda.current_device()

    with torch.cuda.device(device):
        # Warmup
        for _ in range(num_warmup):
            kernel_fn(*args)
            torch.cuda.synchronize(device=device)

        torch.cuda.empty_cache()

        if verbose:
            print(
                f"[Timing] Device: {torch.cuda.get_device_name(device)}, "
                f"warmup={num_warmup}, trials={num_trials}"
            )

        elapsed_times: list[float] = []

        # Timing trials
        for trial in range(num_trials + discard_first):
            torch.cuda.synchronize(device=device)

            elapsed_time_ms = measure_event_window(
                lambda: kernel_fn(*args),
                torch.cuda.Event,
                partial(torch.cuda.synchronize, device=device),
                1,
                prepare=partial(clear_l2_cache, device=device) if clear_cache else None,
            )

            if trial >= discard_first:
                if verbose:
                    print(
                        f"  Trial {trial - discard_first + 1}: {elapsed_time_ms:.3f} ms"
                    )
                elapsed_times.append(elapsed_time_ms)

    return elapsed_times


def time_with_inductor_benchmarker(
    kernel_fn: Callable,
    args: list[Any],
    num_warmup: int = DEFAULT_WARMUP,
    verbose: bool = False,
) -> float:
    """Time using PyTorch Inductor's benchmarker (simplest approach).

    This is a thin wrapper around torch._inductor.runtime.benchmarking.benchmarker,
    which handles CUDA synchronization and timing internally.

    Args:
        kernel_fn: Function to time
        args: Arguments to pass to kernel_fn
        num_warmup: Number of warmup iterations
        verbose: Print timing info

    Returns:
        Elapsed time in milliseconds (single value, not a list)

    Note:
        This uses a private PyTorch API (_inductor) which may change without notice.
    """
    from torch._inductor.runtime.benchmarking import benchmarker

    invoke = partial(kernel_fn, *args)
    warm_up_workload(invoke, num_warmup)
    ms = benchmarker.benchmark_gpu(invoke)

    if verbose:
        print(f"[Timing] Inductor benchmarker: {ms:.4f} ms")

    return ms


def _do_bench(invoke: Callable[[], Any], warmup: int, repeat: int, mode: str):
    import triton.testing

    return triton.testing.do_bench(
        fn=invoke, warmup=warmup, rep=repeat, return_mode=mode,
    )


def triton_mean_windows(
    invoke: Callable[[], Any], *, warmup: int, repeat: int, windows: int = 3
) -> list[float]:
    return [_do_bench(invoke, warmup, repeat, "mean") for _ in range(windows)]


def time_with_triton_do_bench(
    kernel_fn: Callable,
    args: list[Any],
    warmup: int = DEFAULT_WARMUP,
    rep: int = DEFAULT_REPEAT,
    verbose: bool = False,
    device: Optional[torch.device | str] = None,
) -> list[float]:
    """Time using Triton's do_bench with adaptive trial count.

    Triton's do_bench automatically determines the number of trials based on
    warmup/rep time budgets. This is convenient but gives less control.

    Args:
        kernel_fn: Function to time
        args: Arguments to pass to kernel_fn
        warmup: Warmup time budget in milliseconds
        rep: Repetition time budget in milliseconds
        verbose: Print timing info
        device: CUDA device to use

    Returns:
        List of all trial times in milliseconds
    """
    selected = torch.cuda.current_device() if device is None else device
    with torch.cuda.device(selected):
        if verbose:
            print(
                f"[Timing] Using triton.do_bench on {torch.cuda.get_device_name(selected)}"
            )
        return _do_bench(partial(kernel_fn, *args), warmup, rep, "all")


def compute_timing_stats(
    elapsed_times: list[float],
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Compute essential timing statistics.

    Args:
        elapsed_times: List of elapsed times in milliseconds
        device: CUDA device (for recording hardware info)

    Returns:
        Dictionary with timing statistics:
            - mean: Mean time in ms
            - std: Standard deviation in ms
            - min: Minimum time in ms
            - max: Maximum time in ms
            - num_trials: Number of trials
            - all_times: All trial times
            - hardware: GPU name (if device provided)
    """
    readings = np.asarray(elapsed_times)
    reducers = (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max))
    stats: dict[str, Any] = {key: float(reduce(readings)) for key, reduce in reducers}
    stats["num_trials"] = len(elapsed_times)
    stats["all_times"] = list(map(float, elapsed_times))

    if device is not None:
        stats["hardware"] = torch.cuda.get_device_name(device=device)
        stats["device"] = str(device)

    return stats
