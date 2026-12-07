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
from __future__ import annotations
import queue
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

from .config import WorkerConfig
from .model_request import request_fusion
from .prompting import FusionPrompt
from zjlab_agent.llm_output.composition_code import extract_single_python_file, sha256_of_code
from ..artifacts.files import read_text_tail, write_json_snapshot
from .run_workspace import prepare_worker_workspace
from .runner import run_candidate
from .logging_utils import setup_file_logger
from .dedup import register_digest

from utils.providers import get_model_provider


@dataclass
class WorkerState:
    worker_id: str
    iter_index: int
    last_response_id: str | None
    last_error: str | None
    passed: bool


class Worker:
    def __init__(
        self,
        cfg: WorkerConfig,
        problem_path: Path,
        winner_queue: Any,
        cancel_event: Any,
        on_delta: Callable[[str, None]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.problem_path = problem_path
        self.winner_queue = winner_queue
        self.cancel_event = cancel_event
        self.on_delta = on_delta
        self.workspace = prepare_worker_workspace(cfg.workspace_dir)
        self.logger = setup_file_logger(
            self.workspace.logs / "worker.log", name=f"worker-{cfg.worker_id}",
        )

    def run(self) -> None:
        state = WorkerState(
            worker_id=self.cfg.worker_id,
            iter_index=0,
            last_response_id=None,
            last_error=None,
            passed=False,
        )
        write_json_snapshot(self.workspace.root / "state.json", asdict(state))

        prompt = FusionPrompt.prepare(
            self.problem_path, self.cfg.variant_index, self.cfg.enable_reasoning_extras,
            model_name=self.cfg.model, target_platform=self.cfg.target_platform,
        )
        for k in range(1, self.cfg.max_iters + 1):
            if self.cancel_event.is_set():
                self.logger.info("cancel seen; exiting")
                return

            state.iter_index = k
            write_json_snapshot(self.workspace.root / "state.json", asdict(state))

            rp = prompt.render(k, state.last_error)
            prompt_path = self.workspace.prompts / f"iteration_{k}.txt"
            prompt_path.write_text(rp.user, encoding="utf-8")

            result = request_fusion(
                get_model_provider(self.cfg.model), self.cfg.model, rp.system, rp.user,
                timeout_s=self.cfg.llm_timeout_s,
                events_path=self.workspace.responses / f"iteration_{k}.stream.jsonl",
                extras=rp.extras, store_responses=self.cfg.store_responses,
                stop_event=self.cancel_event, on_delta=self.on_delta,
            )

            state.last_response_id = result.get("response_id")
            write_json_snapshot(
                self.workspace.responses / f"iteration_{k}.final.json",
                result,
            )

            if self.cancel_event.is_set():
                self.logger.info("cancel after streaming; exiting")
                return

            # Extract code
            try:
                extracted = extract_single_python_file(result.get("output_text", ""))
            except Exception as e:
                state.last_error = f"EXTRACT_FAIL: {e}"
                self.logger.warning("iteration %d: extract failed: %s", k, e)
                continue

            iter_art_dir = self.workspace.artifacts / f"iteration_{k}"
            latest_dir = self.workspace.latest_artifacts
            iter_art_dir.mkdir(parents=True, exist_ok=True)
            (iter_art_dir / "code.py").write_text(extracted.code, encoding="utf-8")
            (latest_dir / "code.py").write_text(extracted.code, encoding="utf-8")

            # Dedup registration
            sha = sha256_of_code(extracted.code)
            status, owner = register_digest(
                self.cfg.shared_digests_dir, sha, self.cfg.worker_id, k
            )
            if status == "duplicate_cross_worker":
                self.logger.info("duplicate across workers (owner=%s); exiting", owner)
                return
            if status == "duplicate_same_worker":
                self.logger.info("duplicate in same worker; continuing")
                continue

            # Execute
            run_root = self.workspace.runs / f"iteration_{k}"
            run_root.mkdir(parents=True, exist_ok=True)
            rr = run_candidate(
                artifacts_code_path=latest_dir / "code.py",
                run_root=run_root,
                timeout_s=self.cfg.run_timeout_s,
                isolated=self.cfg.isolated,
                deny_network=self.cfg.deny_network,
                cancel_event=self.cancel_event,
            )

            if rr.passed:
                self.logger.info("PASS at iter %d via %s", k, rr.validator_used)
                try:
                    self.winner_queue.put(
                        {
                            "worker_id": self.cfg.worker_id,
                            "iter": k,
                            "validator": rr.validator_used,
                            "runs_dir": str(run_root),
                            "artifacts_dir": str(self.workspace.artifacts),
                        },
                        timeout=0.1,
                    )
                except queue.Full:
                    pass
                state.passed = True
                write_json_snapshot(self.workspace.root / "state.json", asdict(state))
                return

            # Build ERROR_CONTEXT and continue
            out_tail = read_text_tail(rr.stdout_path)
            err_tail = read_text_tail(rr.stderr_path)
            state.last_error = f"RUN_FAIL: {rr.reason}\nSTDOUT_TAIL:\n{out_tail}\nSTDERR_TAIL:\n{err_tail}"
            write_json_snapshot(self.workspace.root / "state.json", asdict(state))

        # Done all iterations
        self.logger.info("exhausted max_iters without PASS")
