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
"""
One-shot pipeline runner: extract → dispatch → compose.

Usage:
  python -m zjlab_agent.fusion.stages.pipeline \
    --problem /abs/path/to/kernelbench_problem.py \
    --extract-model gpt-5 \
    --dispatch-model o4-mini \
    [--dispatch-jobs 1] \
    --compose-model o4-mini \
    --workers 4 --max-iters 5 \
    --llm-timeout-s 1200 --run-timeout-s 1200 \
    --out-root ./.fuse \
    [--verify] [--compose-max-iters 5]

Writes all artifacts into the run directory created by the extractor. The final
composed kernel and composition summary live under <run_dir>/compose_out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..cli_options import add_generation_limits, add_source_backend, add_target_platform
from ..config import PipelineOptions
from .extract import extract_subgraphs_to_json
from .dispatch import resolve_dispatch_jobs
from .dispatch import run as dispatch_run
from .compose import compose
from zjlab_agent.targets.backends import (
    resolve_kernel_target,
)


def run_pipeline(
    problem_path: Path,
    extract_model: str,
    dispatch_model: str | None,
    compose_model: str,
    dispatch_jobs: int | str,
    workers: int,
    max_iters: int,
    llm_timeout_s: int,
    run_timeout_s: int,
    out_root: Path | None = None,
    verify: bool = True,
    compose_max_iters: int = 5,
    target_platform: str = "cuda",
    test_timeout_s: int = 30,
    kernel_backend: str = "triton",
) -> dict:
    resolve_kernel_target(target_platform, kernel_backend)
    options = PipelineOptions(
        extract_model, dispatch_model, compose_model, workers, max_iters,
        llm_timeout_s, run_timeout_s, compose_max_iters, verify, dispatch_jobs,
    )
    selected_dispatch_model = options.dispatch_model_for(problem_path)
    stage_target = {"target_platform": target_platform, "kernel_backend": kernel_backend}

    work_dir, extracted_subgraphs = extract_subgraphs_to_json(
        problem_path=problem_path,
        target_platform=target_platform,
        out_root=out_root,
        **options.extraction_arguments(),
    )
    run_dir = Path(work_dir)
    subgraphs_path = Path(extracted_subgraphs)

    kernels_dir = run_dir / "kernels_out"
    kernels_dir.mkdir(parents=True, exist_ok=True)
    summary_path = dispatch_run(
        subgraphs_path=subgraphs_path,
        out_dir=kernels_dir,
        agent_model=selected_dispatch_model,
        jobs=resolve_dispatch_jobs(options.dispatch_jobs, subgraphs_path),
        max_iters=options.max_iters,
        test_timeout_s=test_timeout_s,
        **stage_target,
    )

    composition_dir = run_dir / "compose_out"
    composition_dir.mkdir(parents=True, exist_ok=True)
    composition = compose(
        problem_path=problem_path,
        subgraphs_path=subgraphs_path,
        kernels_summary_path=summary_path,
        out_dir=composition_dir,
        model_name=options.compose_model,
        verify=options.verify,
        max_iters=options.compose_max_iters,
        **stage_target,
    )
    return {
        "run_dir": str(run_dir),
        "subgraphs": str(subgraphs_path),
        "kernels_summary": str(summary_path),
        "composition": composition,
    }


def main(argv: list[str] | None = None) -> int:
    # Load .env if present for OPENAI_API_KEY, proxies, etc.
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass
    p = argparse.ArgumentParser(
        description="End-to-end pipeline: extract → dispatch → compose"
    )
    p.add_argument("--problem", required=True, help="Absolute path to the problem file")
    p.add_argument("--extract-model", default="gpt-5")
    p.add_argument(
        "--dispatch-model",
        default=None,
        help="ZJlabAgent model (default: gpt-5 for level2 or level3 problems, else o4-mini)",
    )
    p.add_argument(
        "--dispatch-jobs",
        type=str,
        default="2",
        help="Max concurrent ZJlabAgent subgraph tasks (default: 2); use 'auto' to match subgraph count",
    )
    p.add_argument("--compose-model", default="o4-mini")
    add_generation_limits(p, iteration_help="Extractor iter budget")
    p.add_argument("--out-root", default=None)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--compose-max-iters", type=int, default=5)
    add_target_platform(p)
    add_source_backend(p)
    p.add_argument(
        "--test-timeout-s", type=int, help="Per-test timeout (defaults to --run-timeout-s)"
    )
    args = p.parse_args(argv)

    problem_path = Path(args.problem).resolve()
    if not problem_path.is_file():
        print(f"problem not found: {problem_path}")
        return 2

    try:
        res = run_pipeline(
            problem_path=problem_path,
            extract_model=args.extract_model,
            dispatch_model=args.dispatch_model,
            compose_model=args.compose_model,
            dispatch_jobs=args.dispatch_jobs,
            workers=args.workers,
            max_iters=args.max_iters,
            llm_timeout_s=args.llm_timeout_s,
            run_timeout_s=args.run_timeout_s,
            out_root=Path(args.out_root) if args.out_root else None,
            verify=args.verify,
            compose_max_iters=args.compose_max_iters,
            target_platform=args.target_platform,
            kernel_backend=args.kernel_backend,
            test_timeout_s=(
                args.run_timeout_s if args.test_timeout_s is None else args.test_timeout_s
            ),
        )
        print(json.dumps(res, indent=2))
        return 0
    except SystemExit as exc:
        try:
            return int(exc.code) if exc.code is not None else 1
        except (TypeError, ValueError, OverflowError):
            print(str(exc), file=sys.stderr)
            return 1
    except Exception as e:
        print(f"pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
