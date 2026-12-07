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
Extract unique fusable subgraphs and their exact shape signatures from a fused
model produced by zjlab_agent.fusion. Produces a JSON array written to the run directory.

Flow:
1) Run Fuser orchestrator against a KernelBench problem to produce code.py.
2) Ask the LLM to analyze the fused code and emit a JSON array of subgraphs with
   exact input/output/weight shapes. Differences in shapes => different subgraph.
3) Parse the JSON from the LLM output, deduplicate by shape signature, and save
   to <run_dir>/subgraphs.json.

Usage:
  python -m zjlab_agent.fusion.stages.extract --problem /abs/path.py [--model gpt-5]
      [--workers 4] [--max-iters 5] [--llm-timeout-s 2400] [--run-timeout-s 2400]

This script loads .env in CWD (same behavior as Fuser CLI) for OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..cli_options import add_generation_limits, add_target_platform
from ..config import OrchestratorConfig
from ..orchestrator import Orchestrator
from ..run_workspace import PathSafetyError, load_local_environment, prepare_run_workspace, resolve_problem_file
from ..model_request import request_fusion
from ..shape_prompt import build_shape_prompt
from ..subgraph_specs import merge_subgraphs, parse_subgraphs

from ...artifacts.files import read_winner_code
from utils.providers import get_model_provider


def extract_subgraphs_to_json(
    problem_path: Path,
    model_name: str,
    workers: int,
    max_iters: int,
    llm_timeout_s: int,
    run_timeout_s: int,
    target_platform: str = "cuda",
    *,
    out_root: Path | None = None,
) -> tuple[Path, Path]:
    """Run Fuser to produce fused code, then use LLM to emit subgraphs JSON.

    Returns (run_dir, json_path).
    """
    # Run orchestrator
    cfg = OrchestratorConfig.for_winner(
        problem_path=problem_path,
        model=model_name,
        workers=workers,
        max_iters=max_iters,
        llm_timeout_s=llm_timeout_s,
        run_timeout_s=run_timeout_s,
        target_platform=target_platform,
    )
    base_dir = Path.cwd() / ".fuse" if out_root is None else out_root.resolve()
    workspace = prepare_run_workspace(base_dir, create_parents=True)

    orch = Orchestrator(
        cfg,
        run_dir=workspace.run_dir,
        workers_dir=workspace.workers,
        orchestrator_dir=workspace.orchestrator,
    )
    summary = orch.run()
    if summary.winner_worker_id is None or not summary.artifact_path:
        raise SystemExit(f"No passing fused code: {summary.reason}")

    fused_code = read_winner_code(Path(summary.artifact_path))
    if not fused_code.strip():
        raise SystemExit("Winner artifact missing code.py or empty")
    problem_code = problem_path.read_text(encoding="utf-8")

    # Ask LLM for shapes JSON
    system, user = build_shape_prompt(fused_code, problem_code)

    reply = request_fusion(
        get_model_provider(model_name), model_name, system, user,
        timeout_s=llm_timeout_s,
        events_path=workspace.orchestrator / "subgraphs.stream.jsonl",
        extras={"text": {"format": {"type": "text"}}},
    )
    output_text = reply["output_text"]
    try:
        if not output_text and reply.get("error"):
            raise ValueError(reply["error"])
        subgraphs = merge_subgraphs(parse_subgraphs(output_text))
    except ValueError as exc:
        raw_output = workspace.orchestrator / "subgraphs.raw.txt"
        raw_output.write_text(output_text, encoding="utf-8")
        raise SystemExit(f"Failed to parse LLM JSON: {exc}") from exc

    out_path = workspace.run_dir / "subgraphs.json"
    out_path.write_text(json.dumps(subgraphs, indent=2), encoding="utf-8")
    return workspace.run_dir, out_path


def _extract_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract unique subgraphs with shapes (JSON)"
    )
    p.add_argument(
        "--problem", required=True, help="Absolute path to KernelBench problem file"
    )
    p.add_argument("--model", default="gpt-5", help="OpenAI model name (Responses API)")
    add_generation_limits(p, llm_timeout_s=2400, run_timeout_s=2400)
    add_target_platform(p)
    return p


def main(argv: list[str] | None = None) -> int:
    load_local_environment()
    options = vars(_extract_parser().parse_args(argv))
    try:
        problem_path = resolve_problem_file(options.pop("problem"))
    except PathSafetyError as error:
        print(str(error), file=sys.stderr)
        return 2

    _, json_path = extract_subgraphs_to_json(
        problem_path=problem_path, model_name=options.pop("model"), **options,
    )
    print(str(json_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
