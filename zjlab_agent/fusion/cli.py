from __future__ import annotations

# Copyright (c) Meta Platforms, Inc. and affiliates.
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
import argparse
import sys
import multiprocessing as mp
from pathlib import Path

from .cli_options import add_generation_limits, add_target_platform
from ..artifacts.files import write_json_snapshot
from .constants import ExitCode
from .config import OrchestratorConfig
from .run_workspace import PathSafetyError, load_local_environment, prepare_run_workspace, resolve_problem_file
from .logging_utils import setup_file_logger
from .orchestrator import Orchestrator

FUSE_BASE_DIR = Path.cwd() / ".fuse"


def _run_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fuse run", description="Fuse Orchestrator — first-wins runner"
    )
    p.add_argument(
        "--problem", required=True, help="Absolute path to the Python problem file"
    )
    p.add_argument(
        "--model",
        default="gpt-5",
        help="OpenAI model name (Responses API, default: gpt-5)",
    )
    add_generation_limits(p, max_iters=10, llm_timeout_s=120, run_timeout_s=180)
    p.add_argument("--stream", dest="stream_mode", choices=["all", "winner", "none"], default="all")
    p.add_argument("--store-responses", action="store_true", default=False)
    p.add_argument("--isolated", action="store_true", default=False)
    p.add_argument("--deny-network", action="store_true", default=False)
    p.add_argument("--enable-reasoning-extras", action="store_true", default=True)
    add_target_platform(p)
    return p


def cmd_run(argv: list[str]) -> int:
    load_local_environment()
    options = vars(_run_parser().parse_args(argv))
    try:
        problem_path = resolve_problem_file(options.pop("problem"))
    except PathSafetyError as e:
        print(str(e), file=sys.stderr)
        return int(ExitCode.INVALID_ARGS)

    cfg = OrchestratorConfig(problem_path=problem_path, **options)
    try:
        workspace = prepare_run_workspace(FUSE_BASE_DIR)
    except FileExistsError:
        print("Run directory already exists unexpectedly; retry.", file=sys.stderr)
        return int(ExitCode.GENERIC_FAILURE)

    orch_dir = workspace.orchestrator
    run_dir = workspace.run_dir

    write_json_snapshot(
        orch_dir / "metadata.json", {"run_id": workspace.run_id, "config": cfg.metadata()},
    )

    logger = setup_file_logger(orch_dir / "orchestrator.log")
    logger.info("created run %s at %s", workspace.run_id, run_dir)

    # Start the run and print path immediately for discoverability
    print(str(run_dir))

    # Spawn orchestrator and execute first-wins
    mp.set_start_method("spawn", force=True)
    orch = Orchestrator(
        cfg, run_dir=run_dir, workers_dir=workspace.workers, orchestrator_dir=orch_dir, logger=logger,
    )
    summary = orch.run()

    return int(ExitCode.for_result(
        winner=summary.winner_worker_id, artifact=summary.artifact_path, reason=summary.reason,
    ))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        return cmd_run(argv[1:])
    error = (
        f"unknown subcommand: {argv[0]}"
        if argv
        else "usage: fuse run --problem /abs/path.py [--model <name>] [flags]"
    )
    print(error, file=sys.stderr)
    return int(ExitCode.INVALID_ARGS)


if __name__ == "__main__":
    sys.exit(main())
