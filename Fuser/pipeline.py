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
  python -m Fuser.pipeline \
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

from .subgraph_extractor import extract_subgraphs_to_json
from .dispatch_kernel_agent import resolve_dispatch_jobs
from .dispatch_kernel_agent import run as dispatch_run
from .compose_end_to_end import compose
from triton_kernel_agent.platform_config import get_platform_choices, get_platform
from triton_kernel_agent.kernel_backend import (
    get_kernel_backend,
    get_kernel_backend_choices,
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
    platform = get_platform(target_platform)
    backend = get_kernel_backend(kernel_backend)
    if not backend.supports_platform(platform.name):
        raise ValueError(
            f"Kernel backend {backend.name!r} does not support platform {platform.name!r}"
        )
    if dispatch_model is None:
        problem_location = problem_path.as_posix()
        advanced_level = any(f"level{level}/" in problem_location for level in (2, 3))
        dispatch_model = "gpt-5" if advanced_level else "o4-mini"

    work_dir, extracted_subgraphs = extract_subgraphs_to_json(
        problem_path=problem_path,
        model_name=extract_model,
        workers=workers,
        max_iters=max_iters,
        llm_timeout_s=llm_timeout_s,
        run_timeout_s=run_timeout_s,
        target_platform=target_platform,
        out_root=out_root,
    )
    run_dir = Path(work_dir)
    subgraphs_path = Path(extracted_subgraphs)

    kernels_dir = run_dir / "kernels_out"
    kernels_dir.mkdir(parents=True, exist_ok=True)
    summary_path = dispatch_run(
        subgraphs_path=subgraphs_path,
        out_dir=kernels_dir,
        agent_model=dispatch_model,
        jobs=resolve_dispatch_jobs(dispatch_jobs, subgraphs_path),
        target_platform=target_platform,
        kernel_backend=kernel_backend,
        max_iters=max_iters,
        test_timeout_s=test_timeout_s,
    )

    composition_dir = run_dir / "compose_out"
    composition_dir.mkdir(parents=True, exist_ok=True)
    composition = compose(
        problem_path=problem_path,
        subgraphs_path=subgraphs_path,
        kernels_summary_path=summary_path,
        out_dir=composition_dir,
        model_name=compose_model,
        verify=verify,
        max_iters=compose_max_iters,
        target_platform=target_platform,
        kernel_backend=kernel_backend,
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
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-iters", type=int, default=5, help="Extractor iter budget")
    p.add_argument("--llm-timeout-s", type=int, default=1200)
    p.add_argument("--run-timeout-s", type=int, default=1200)
    p.add_argument("--out-root", default=None)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--compose-max-iters", type=int, default=5)
    p.add_argument(
        "--target-platform",
        default="cuda",
        choices=get_platform_choices(),
        help="Target platform",
    )
    p.add_argument(
        "--kernel-backend",
        default="triton",
        choices=get_kernel_backend_choices(),
        help="Kernel source backend (default: triton)",
    )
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
