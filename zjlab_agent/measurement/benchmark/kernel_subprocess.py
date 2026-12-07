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
A task-agnostic, profiling-only benchmark script for Triton kernels.
This script ONLY benchmarks candidate kernels without correctness checks.
Assumes correctness has been verified upstream.

Design:
- Skips correctness verification (assumes already verified)
- Only runs candidate kernels
- Fast profiling for iterative optimization loops
- Uses shared utilities from timing.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from functools import partial
from pathlib import Path
from typing import Any, Callable, NoReturn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from zjlab_agent.measurement.benchmark.device_events import (
    DEFAULT_REPEAT, DEFAULT_WARMUP, add_timing_arguments, measure_event_windows,
)
from zjlab_agent.measurement.benchmark.kernel_binding import prepare_kernel_call
from zjlab_agent.measurement.benchmark.timing import triton_mean_windows
from zjlab_agent.measurement.benchmark.workload import (
    import_module,
    load_problem_interface,
    prepare_inputs,
)

import torch


def _preview_output(invoke: Callable[[], torch.Tensor], name: str) -> torch.Tensor:
    """Run one untimed invocation under inference mode."""
    try:
        with torch.inference_mode():
            return invoke()
    except Exception as error:
        raise RuntimeError(f"{name} failed to execute: {error}") from error


def _benchmark(
    invoke: Callable[[], Any],
    name: str,
    warmup: int = DEFAULT_WARMUP,
    rep: int = DEFAULT_REPEAT,
) -> tuple[float, list[float]]:
    """Benchmark a prepared invocation using the configured timing windows."""
    try:
        samples = triton_mean_windows(invoke, warmup=warmup, repeat=rep)
        ms = statistics.median(samples)
        print(f"{name}: {ms:.4f} ms (median of 3 timing windows)")
        return ms, samples
    except Exception as exc:
        print(f"❌ {name}: Benchmark failed: {exc}")
        return float("inf"), []


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Task-agnostic Triton kernel benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    required_paths = (
        ("--problem", "Path to problem file (must define Model and get_inputs)"),
        ("--kernel", "Path to kernel file (must define kernel_function)"),
    )
    for option, description in required_paths:
        parser.add_argument(option, type=Path, required=True, help=description)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Include PyTorch reference model in benchmark",
    )
    add_timing_arguments(parser)
    parser.add_argument("--size", type=int, default=4096, help="Problem size N")
    for flag, choices, default in (
        ("--device", ["cuda", "cpu"], "cuda"),
        ("--dtype", ["float32", "float16", "bfloat16"], "bfloat16"),
    ):
        parser.add_argument(flag, choices=choices, default=default)
    parser.add_argument("--json", type=Path, help="Save results to JSON file")
    parser.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    args.problem = args.problem.resolve()
    args.kernel = args.kernel.resolve()
    return args


def _load_problem(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[type, tuple, list, torch.nn.Module | None]:
    """Load problem interface, prepare inputs, and optionally create baseline model.

    Returns:
        Tuple of (Model class, inputs, init_inputs, baseline_model or None)
    """
    Model, get_inputs, get_init_inputs = load_problem_interface(args.problem)

    # Check for optional benchmark config override
    try:
        problem_mod = import_module(args.problem, "problem")
        get_benchmark_config = getattr(problem_mod, "get_benchmark_config", None)
        if get_benchmark_config is not None:
            config = get_benchmark_config()
            args.warmup = config.get("warmup", args.warmup)
            args.repeat = config.get("repeat", args.repeat)
            if not args.quiet:
                print(
                    f"Using problem-specific config: "
                    f"warmup={args.warmup}, repeat={args.repeat}"
                )
    except Exception:
        pass

    inputs = prepare_inputs(get_inputs, device=device, dtype=dtype)

    init_inputs = get_init_inputs() if get_init_inputs is not None else []
    if not isinstance(init_inputs, (tuple, list)):
        init_inputs = [init_inputs]

    # Create baseline model if requested
    baseline_model = None
    if args.baseline:
        baseline_model = Model(*init_inputs).to(device=device, dtype=dtype)
        baseline_model.eval()
        out = _preview_output(partial(baseline_model, *inputs), "Reference")
        if not args.quiet:
            print(f"Reference output shape: {out.shape}, dtype: {out.dtype}")
            print()

    return Model, inputs, init_inputs, baseline_model


def _save_results(results: dict[str, Any], path: Path) -> None:
    """Save benchmark results to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results saved to: {path}")


def _resolve_dtype(kernel: Path, requested: str) -> torch.dtype:
    choices = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    try:
        source = kernel.read_text().lower()
    except Exception:
        return choices[requested]
    for dtype, markers in (
        ("bfloat16", ("bfloat16",)),
        ("float16", ("float16", "half")),
        ("float32", ("float32",)),
    ):
        if any(marker in source for marker in markers):
            return choices[dtype]
    return choices[requested]


def _print_header(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> None:
    if not args.quiet:
        print("=" * 80)
        print("TRITON KERNEL PROFILING")
        print("=" * 80)
        print(f"Problem: {args.problem.name}")
        print(f"Size: {args.size}")
        print(f"Device: {device}, Dtype: {dtype}")
        print(f"Warmup: {args.warmup}, Repeat: {args.repeat}")
        print()


def _benchmark_explicit_suite(args: argparse.Namespace, problem: Any, device: torch.device) -> None:
    from zjlab_agent.case_suite import benchmark_cases

    kernel = import_module(args.kernel, "case_benchmark_kernel").kernel_function
    measure = partial(
        measure_event_windows, runtime=torch.cuda, warmup=args.warmup, repeat=args.repeat,
    )
    target = getattr(problem, "KERNELAGENT_OPTIMIZATION_TARGET", "forward")
    kernels = {args.kernel.stem: benchmark_cases(problem, kernel, device, target, measure)}
    if args.baseline:
        kernels["pytorch_reference"] = benchmark_cases(problem, None, device, target, measure)
    if args.json:
        _save_results({"kernels": kernels}, args.json)


def _record_kernel_failure(
    args: argparse.Namespace,
    results: dict[str, Any],
    message: str,
    error: Exception,
) -> NoReturn:
    print(f"❌ {message}: {error}")
    results["kernels"][args.kernel.stem] = {"time_ms": float("inf"), "error": str(error)}
    if args.json:
        _save_results(results, args.json)
    sys.exit(1)


def _benchmark_single_case(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> None:
    try:
        Model, inputs, init_inputs, baseline_model = _load_problem(args, device, dtype)
    except Exception as exc:
        print(f"❌ Failed to load problem: {exc}")
        sys.exit(1)

    results: dict[str, Any] = {
        "problem": str(args.problem),
        "size": args.size,
        "device": str(device),
        "dtype": str(dtype),
        "warmup": args.warmup,
        "repeat": args.repeat,
        "kernels": {},
    }

    # Benchmark baseline (if requested)
    baseline_time = None
    if baseline_model is not None:
        if not args.quiet:
            print("1. PyTorch Reference")
        baseline_time, baseline_samples = _benchmark(
            partial(baseline_model, *inputs), "PyTorch", args.warmup, args.repeat
        )
        results["kernels"]["pytorch_reference"] = {
            "time_ms": baseline_time,
            "samples_ms": baseline_samples,
            "speedup": 1.0,
        }
        if not args.quiet:
            print()

    # Load and prepare kernel
    kernel_name = args.kernel.stem
    if not args.quiet:
        idx = 2 if args.baseline else 1
        print(f"{idx}. Candidate: {kernel_name}")

    try:
        kernel_fn, kernel_init_args = prepare_kernel_call(
            args.kernel, Model, baseline_model, init_inputs, device, dtype, args.quiet
        )
    except Exception as exc:
        _record_kernel_failure(args, results, "Failed to load kernel", exc)

    try:
        invoke = partial(kernel_fn, *inputs, *kernel_init_args)
        out = _preview_output(invoke, kernel_name)
        if not args.quiet:
            print(f"✓ {kernel_name} executes successfully")
            print(f"  Output shape: {out.shape}, dtype: {out.dtype}")
    except Exception as exc:
        _record_kernel_failure(args, results, f"{kernel_name} failed", exc)

    kernel_time, kernel_samples = _benchmark(invoke, kernel_name, args.warmup, args.repeat)
    results["kernels"][kernel_name] = {
        "time_ms": kernel_time, "samples_ms": kernel_samples,
        "path": str(args.kernel),
    }

    # Calculate speedup
    if baseline_time is not None and kernel_time != float("inf"):
        speedup = baseline_time / kernel_time
        results["kernels"][kernel_name]["speedup"] = speedup
        if not args.quiet:
            print(f"Speedup vs PyTorch: {speedup:.2f}x")

    if args.json:
        _save_results(results, args.json)


def main() -> None:
    args = _parse_args()
    torch.manual_seed(0)
    device = torch.device(args.device)
    dtype = _resolve_dtype(args.kernel, args.dtype)
    _print_header(args, device, dtype)

    problem = import_module(args.problem, "case_benchmark_problem")
    if (
        hasattr(problem, "get_test_cases")
        or getattr(problem, "KERNELAGENT_OPTIMIZATION_TARGET", "forward") == "backward"
    ):
        _benchmark_explicit_suite(args, problem, device)
        return
    _benchmark_single_case(args, device, dtype)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBenchmark interrupted")
        sys.exit(130)
    except Exception as exc:
        print(f"❌ Unexpected error: {exc}")
        sys.exit(1)
