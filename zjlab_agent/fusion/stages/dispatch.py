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
Dispatch subgraphs (from subgraphs.json) to ZJlabAgent to generate Triton kernels.

For each JSON item (a unique, shape-specific subgraph), we synthesize a clear
problem description that enumerates ops, exact shapes, and a PyTorch reference
function. We then invoke ZJlabAgent to generate and verify a kernel.

Outputs:
- A per-subgraph directory containing the agent session artifacts
- A summary JSON mapping subgraph ids to generation results

Usage:
  python -m zjlab_agent.fusion.stages.dispatch --subgraphs /abs/path/to/subgraphs.json \
      [--agent-model gpt-5] [--out-dir ./kernels_out] [--jobs 1]

Requirements:
- OPENAI_API_KEY (.env in CWD or environment)
- jinja2 installed (used by ZJlabAgent prompt manager)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
import concurrent.futures as _futures

from dotenv import load_dotenv

try:
    from zjlab_agent import KernelGenerationAgent
except Exception:  # pragma: no cover - import-time dependency
    KernelGenerationAgent = None  # type: ignore

from zjlab_agent.fusion.dispatch_problem import render_subgraph_problem as _synthesize_problem_description
from zjlab_agent.fusion.route_execution import generation_session
from zjlab_agent.fusion.subgraph_specs import InvalidSubgraphArtifact, read_subgraph_artifact
from zjlab_agent.targets.devices import (
    get_platform_choices,
    PlatformConfig,
)
from zjlab_agent.targets.backends import (
    KernelBackendConfig,
    KernelBundle,
    resolve_kernel_target,
    get_kernel_backend_choices,
)


def _write_dispatch_summary(
    sid: str,
    sg_dir: Path,
    result: dict[str, Any],
    platform: PlatformConfig,
    backend: KernelBackendConfig,
) -> dict[str, Any]:
    if not result.get("success"):
        return {
            "id": sid,
            "success": False,
            "message": result.get("message"),
            "session_dir": result.get("session_dir"),
        }

    kernel_code = result.get("kernel_code", "")
    try:
        files: dict[str, str]
        if isinstance(kernel_code, KernelBundle):
            files = dict(kernel_code.files)
        elif isinstance(kernel_code, dict):
            files = dict(kernel_code)
        else:
            files = {"kernel.py": str(kernel_code)}
        payload = KernelBundle(files)
        payload.require(backend)
        files = dict(payload.files)
    except (AttributeError, TypeError, ValueError) as exc:
        return {
            "id": sid,
            "success": False,
            "message": f"invalid {backend.name} artifact: {exc}",
            "session_dir": result.get("session_dir"),
        }
    for name, content in files.items():
        (sg_dir / name).write_text(content, encoding="utf-8")
    return {
        "id": sid,
        "success": True,
        "worker_id": result.get("worker_id"),
        "rounds": result.get("rounds"),
        "session_dir": result.get("session_dir"),
        "kernel_backend": backend.name,
        "target_platform": platform.name,
        "artifact_dir": str(sg_dir.resolve()),
        "files": {
            name: str((sg_dir / name).resolve()) for name in files
        },
        "kernel_path": str((sg_dir / "kernel.py").resolve()),
    }


def run(
    subgraphs_path: Path,
    out_dir: Path,
    agent_model: str | None = None,
    jobs: int = 1,
    target_platform: str = "cuda",
    max_iters: int = 10,
    no_cusolver: bool = False,
    test_timeout_s: int = 30,
    kernel_backend: str = "triton",
) -> Path:
    """Dispatch subgraphs to ZJlabAgent with optional parallelism.

    jobs controls the number of concurrent subgraph generations. Default=1
    preserves previous behavior and avoids GPU/LLM contention.
    """
    if KernelGenerationAgent is None:
        raise SystemExit(
            "ZJlabAgent not available. Ensure the package is importable."
        )

    try:
        items = read_subgraph_artifact(subgraphs_path)
    except InvalidSubgraphArtifact as error:
        raise SystemExit(str(error)) from None

    out_dir.mkdir(parents=True, exist_ok=True)

    platform, backend = resolve_kernel_target(target_platform, kernel_backend)
    # Worker function: create a dedicated agent instance per subgraph to avoid
    # cross-thread state interactions inside the agent/manager.
    def _handle_one(idx_item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, item = idx_item
        sid = str(item.get("id", f"subgraph_{idx}"))
        pdesc = _synthesize_problem_description(
            item, target_platform=platform, kernel_backend=backend.name
        )
        sg_dir = out_dir / sid
        sg_dir.mkdir(parents=True, exist_ok=True)
        (sg_dir / "problem.txt").write_text(pdesc, encoding="utf-8")

        # Pin ZJlabAgent concurrency defaults: 4 workers, max_iters rounds
        with generation_session(
            KernelGenerationAgent, platform, backend,
            num_workers=4,
            max_rounds=max_iters,
            model_name=agent_model,
            no_cusolver=no_cusolver,
            test_timeout_s=max(test_timeout_s, backend.verification_timeout_s),
        ) as agent:
            try:
                result = agent.generate_kernel(problem_description=pdesc, test_code=None)
            except Exception as exc:
                return idx, {"id": sid, "success": False, "error": str(exc)}

        return idx, _write_dispatch_summary(sid, sg_dir, result, platform, backend)

    # Submit tasks with bounded concurrency
    jobs = max(1, int(jobs or 1))
    ordered_inputs: list[tuple[int, dict[str, Any]]] = list(enumerate(items, start=1))
    results: dict[int, dict[str, Any]] = {}
    if jobs == 1:
        for pair in ordered_inputs:
            i, res = _handle_one(pair)
            results[i] = res
    else:
        with _futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            futures = [ex.submit(_handle_one, pair) for pair in ordered_inputs]
            for fut in _futures.as_completed(futures):
                i, res = fut.result()
                results[i] = res

    # Preserve input order in summary output
    summary: list[dict[str, Any]] = [results[i] for i in sorted(results.keys())]
    out_summary = out_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_summary


def resolve_dispatch_jobs(jobs: int | str, subgraphs_path: Path) -> int:
    """Convert an explicit limit or the subgraph count to a worker count."""
    if isinstance(jobs, str) and jobs.strip().lower() == "auto":
        try:
            return max(1, len(read_subgraph_artifact(subgraphs_path)))
        except (OSError, ValueError, RecursionError):
            return 1

    try:
        return max(1, int(jobs))
    except (TypeError, ValueError, OverflowError):
        return 1


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(
        description="Generate backend kernels for subgraphs via ZJlabAgent"
    )
    p.add_argument(
        "--subgraphs", required=True, help="Path to subgraphs.json produced by Fuser"
    )
    p.add_argument(
        "--out-dir",
        default="kernels_out",
        help="Output directory for per-subgraph artifacts",
    )
    p.add_argument(
        "--agent-model", default=None, help="Override ZJlabAgent model name (optional)"
    )
    p.add_argument(
        "--jobs",
        type=str,
        default="2",
        help="Max concurrent subgraphs to dispatch (default: 2); use 'auto' to match subgraph count",
    )
    p.add_argument(
        "--test-timeout-s",
        type=int,
        default=30,
        help="Timeout for each test (default: 30s)",
    )
    p.add_argument(
        "--target-platform",
        default="cuda",
        choices=get_platform_choices(),
        help="Target platform (default: cuda)",
    )
    p.add_argument(
        "--kernel-backend",
        default="triton",
        choices=get_kernel_backend_choices(),
        help="Kernel source backend (default: triton)",
    )
    p.add_argument(
        "--no-cusolver",
        action="store_true",
        help="Disable cuSolver library usage in generated kernels",
    )
    args = p.parse_args(argv)

    subgraphs_path = Path(args.subgraphs).resolve()
    if not subgraphs_path.is_file():
        print(f"subgraphs file not found: {subgraphs_path}", file=os.sys.stderr)
        return 2
    out_dir = Path(args.out_dir).resolve()

    summary_path = run(
        subgraphs_path,
        out_dir,
        agent_model=args.agent_model,
        jobs=resolve_dispatch_jobs(args.jobs, subgraphs_path),
        target_platform=args.target_platform,
        kernel_backend=args.kernel_backend,
        no_cusolver=args.no_cusolver,
        test_timeout_s=args.test_timeout_s,
    )
    print(str(summary_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
