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

"""Example demonstrating multi-strategy kernel optimization using OptimizationManager.

This script shows how to use the OptimizationManager to optimize a Triton kernel
using different search strategies:
- beam_search: Maintain top-N kernels, explore M bottlenecks each
- greedy: Simple single-best optimization with early termination
- noop: Dry-run without GPU hardware (returns initial kernel unchanged)

The OptimizationManager orchestrates parallel workers and persists optimization
history to a JSON database for analysis and resumption.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zjlab_agent.optimization.search_session import OptimizationManager
from zjlab_agent.artifacts.bundles import MUSA_SOURCE_FILES, write_bundle_files
from zjlab_agent.backend_registry import KernelBundle, extract_kernel_bundle

load_dotenv()

# Hardcoded config directory relative to this script.
_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"


def _strategy_configs(selection: str) -> list[tuple[str, Path]]:
    if selection != "all":
        return [(selection, _CONFIGS_DIR / f"{selection}.yaml")]
    configs = sorted(_CONFIGS_DIR.glob("*.yaml"), key=lambda path: path.stem)
    return [(path.stem, path) for path in configs]


def _print_section(title: str, *, leading_blank: bool = True) -> None:
    border = "=" * 80
    prefix = "\n" if leading_blank else ""
    print(f"{prefix}{border}\n{title}\n{border}")


def _optimize_with_config(
    strategy: str,
    config_path: Path,
    kernel_code: str,
    problem_file: Path,
    test_code: str,
    log_dir: Path,
    max_rounds: int | None = None,
    model: str | None = None,
) -> dict:
    """Run a single strategy using its config file."""
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}")
        sys.exit(1)

    _print_section(f"{strategy.upper()} OPTIMIZATION")
    print(f"Config: {config_path}")

    strategy_directory = log_dir / strategy
    model_override = {"openai_model": model} if model else {}
    manager = OptimizationManager(
        config=str(config_path),
        log_dir=strategy_directory,
        database_path=strategy_directory / "program_db.json",
        **model_override,
    )

    return manager.run_optimization(
        initial_kernel=kernel_code,
        problem_file=problem_file,
        test_code=test_code,
        max_rounds=max_rounds,
    )


def summarize_result(result: dict) -> dict:
    """Return a compact, serializable optimization outcome."""

    initial = float(result.get("initial_kernel_time_ms", float("inf")))
    best = float(result.get("best_time_ms", float("inf")))
    candidate_count = len(result.get("top_kernels") or [])
    improved = (
        candidate_count > 0
        and math.isfinite(initial)
        and math.isfinite(best)
        and best < initial
    )
    improvement_pct = (
        (initial - best) / initial * 100.0
        if math.isfinite(initial) and initial > 0 and math.isfinite(best)
        else None
    )
    if not result.get("success"):
        status = "FAILED"
    elif candidate_count == 0:
        status = "DEGRADED"
    elif improved:
        status = "SUCCESS"
    else:
        status = "NO_GAIN"
    return {
        "status": status,
        "success": bool(result.get("success")),
        "candidate_count": candidate_count,
        "initial_time_ms": initial if math.isfinite(initial) else None,
        "best_time_ms": best if math.isfinite(best) else None,
        "pytorch_baseline_ms": result.get("pytorch_baseline_ms"),
        "total_rounds": int(result.get("total_rounds", 0)),
        "improvement_pct": improvement_pct,
    }


def write_best_kernel(result: dict, strategy_name: str, kernel_dir: Path) -> dict:
    """Persist the serialized best kernel and a materialized native bundle."""

    paths: dict[str, str | None] = {
        "serialized_kernel": None,
        "best_bundle_dir": None,
    }
    kernel_code = result.get("kernel_code")
    if not kernel_code:
        return paths
    output_file = kernel_dir / f"optimized_kernel_{strategy_name.lower()}.py"
    output_file.write_text(kernel_code, encoding="utf-8")
    paths["serialized_kernel"] = str(output_file)
    bundle = extract_kernel_bundle(kernel_code)
    if bundle is not None:
        bundle_dir = kernel_dir / "best_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        write_bundle_files(bundle, bundle_dir)
        paths["best_bundle_dir"] = str(bundle_dir)
    return paths


def print_result(result: dict, strategy_name: str, kernel_dir: Path) -> dict:
    """Print optimization result and save the best kernel."""
    summary = summarize_result(result)
    _print_section(f"{strategy_name} OPTIMIZATION ({summary['status']})")
    if result["success"]:
        print(f"Best time: {result['best_time_ms']:.4f} ms")
        print(f"Total rounds: {result['total_rounds']}")
        print(f"Top kernels found: {len(result['top_kernels'])}")

        # Show top kernels summary
        if result["top_kernels"]:
            print("\nTop kernels performance:")
            for i, kernel in enumerate(result["top_kernels"][:3], 1):
                print(f"  {i}. {kernel['time_ms']:.4f}ms (gen {kernel['generation']})")

        paths = write_best_kernel(result, strategy_name, kernel_dir)
        if paths["serialized_kernel"]:
            print(f"\nSaved optimized kernel to: {paths['serialized_kernel']}")
        if paths["best_bundle_dir"]:
            print(f"Materialized best bundle at: {paths['best_bundle_dir']}")
    else:
        print("Check logs for details")
        paths = {"serialized_kernel": None, "best_bundle_dir": None}
    return {**summary, **paths}


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Optimize Triton kernels using different search strategies"
    )
    parser.add_argument(
        "--strategy",
        default="beam_search",
        help="Optimization strategy to use, or 'all' to run every config in configs/ (default: beam_search)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum optimization rounds (default: 5)",
    )
    parser.add_argument(
        "--model",
        help="Override the optimization model from the strategy config",
    )
    parser.add_argument(
        "--kernel-dir",
        type=Path,
        required=True,
        help="Directory containing kernel.py, problem.py, and test.py",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        help="Write a compact machine-readable result (default: <kernel-dir>/optimization_result.json)",
    )

    args = parser.parse_args()

    # Setup paths
    kernel_dir = args.kernel_dir.resolve()
    kernel_file = kernel_dir / "input.py"  # Use input.py as initial
    problem_file = kernel_dir / "problem.py"
    test_file = kernel_dir / "test.py"
    log_dir = kernel_dir / "opt_manager_logs"

    if not problem_file.exists():
        print(f"ERROR: problem.py not found in {kernel_dir}")
        sys.exit(1)

    if not test_file.exists():
        print(f"ERROR: test.py not found in {kernel_dir}")
        sys.exit(1)

    # Read source files
    if all((kernel_dir / name).exists() for name in MUSA_SOURCE_FILES):
        kernel_code = KernelBundle(
            {name: (kernel_dir / name).read_text() for name in MUSA_SOURCE_FILES}
        ).render_for_prompt()
    else:
        kernel_code = kernel_file.read_text()
    test_code = test_file.read_text()

    # Print header
    _print_section("OptimizationManager - Multi-Strategy Kernel Optimization", leading_blank=False)
    print(f"Kernel file: {kernel_file}")
    print(f"Problem file: {problem_file}")
    print(f"Strategy: {args.strategy}")
    print(f"Max rounds: {args.max_rounds}")
    print(f"Log directory: {log_dir}")

    results = {}
    for strategy, config_path in _strategy_configs(args.strategy):
        result = _optimize_with_config(
            strategy,
            config_path,
            kernel_code,
            problem_file,
            test_code,
            log_dir,
            max_rounds=args.max_rounds,
            model=args.model,
        )
        results[strategy] = result
        summary = print_result(result, strategy.upper(), kernel_dir)
        if args.strategy != "all":
            result_json = (args.result_json or kernel_dir / "optimization_result.json").resolve()
            result_json.parent.mkdir(parents=True, exist_ok=True)
            result_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Optimization result JSON: {result_json}")

    if args.strategy == "all":
        _print_section("STRATEGY COMPARISON")
        for name, result in results.items():
            status = "+" if result["success"] else "-"
            time_str = f"{result['best_time_ms']:.4f}ms" if result["success"] else "N/A"
            print(f"  {status} {name:15} - Best: {time_str}")


if __name__ == "__main__":
    main()
