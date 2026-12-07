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

import multiprocessing as mp
import signal
import tarfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from logging import Logger
from pathlib import Path
from queue import Empty, Full
from tempfile import TemporaryDirectory
from typing import Any

from dotenv import load_dotenv

from zjlab_agent.artifacts.files import write_json_snapshot
from zjlab_agent.platform.mp_context import primitives_for

from .config import OrchestratorConfig, ResultSummary, WorkerConfig
from .logging_utils import redact, setup_file_logger


def _worker_process_main(
    config: WorkerConfig,
    problem_path: Path,
    winner_queue: Any,
    cancel_event: Any,
    console_queue: Any,
) -> None:
    from .worker import Worker

    load_dotenv()

    def report_delta(delta: str) -> None:
        try:
            console_queue.put_nowait(delta)
        except (Full, OSError, ValueError):
            pass

    if console_queue is not None:
        # Stream deltas can be dropped during shutdown. They must not keep a
        # child alive while its parent is stopping or waiting to join it.
        console_queue.cancel_join_thread()
    Worker(
        cfg=config,
        problem_path=problem_path,
        winner_queue=winner_queue,
        cancel_event=cancel_event,
        on_delta=report_delta if console_queue is not None else None,
    ).run()


def _read_stream(channels: dict[str, Any], write, stop: threading.Event) -> None:
    last_flush = dict.fromkeys(channels, 0.0)
    while not stop.is_set():
        now = time.monotonic()
        for worker_id, channel in channels.items():
            if now - last_flush[worker_id] < 0.05:
                continue
            picked = []
            while not stop.is_set():
                try:
                    picked.append(channel.get_nowait())
                except Empty:
                    break
            if picked:
                last_flush[worker_id] = now
                write(worker_id, redact("".join(picked)))
        stop.wait(0.02)


class Orchestrator:
    def __init__(
        self,
        cfg: OrchestratorConfig,
        run_dir: Path,
        workers_dir: Path,
        orchestrator_dir: Path,
        *,
        logger: Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.workers_dir = workers_dir
        self.orchestrator_dir = orchestrator_dir
        self.logger = logger if logger is not None else setup_file_logger(orchestrator_dir / "orchestrator.log")
        self.target_platform = cfg.target_platform
        self._mp = primitives_for(self.target_platform)
        self.cancel_event = self._mp.Event()
        self._winner_id: str | None = None
        self._completed_run = False

    def _make_worker_cfg(self, index: int) -> WorkerConfig:
        config = WorkerConfig.for_run(
            self.cfg, index,
            run_dir=self.run_dir, workers_dir=self.workers_dir,
            orchestrator_dir=self.orchestrator_dir, target_platform=self.target_platform,
        )
        config.workspace_dir.mkdir(parents=True, exist_ok=True)
        return config

    @contextmanager
    def _signal_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        def request_cancel(signum: int, frame: Any) -> None:  # pragma: no cover
            self.logger.info("received signal %s; canceling", signum)
            self.cancel_event.set()

        handlers = {}
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                handlers[signum] = signal.signal(signum, request_cancel)
            yield
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    @contextmanager
    def _capture_streams(self, channels: dict[str, Any]):
        if not channels:
            yield
            return
        stream_path = self.orchestrator_dir / "stream.log"
        stream_path.parent.mkdir(parents=True, exist_ok=True)
        stop = threading.Event()
        mode = self.cfg.stream_mode
        with stream_path.open("a", encoding="utf-8") as log:
            def write(worker_id: str, value: str) -> None:
                text = f"[{worker_id}] {value}"
                try:
                    log.write(text)
                    log.flush()
                except (OSError, ValueError):
                    pass
                if mode == "all" or (mode == "winner" and self._winner_id == worker_id):
                    try:
                        print(text, end="", flush=True)
                    except (OSError, ValueError):
                        pass

            thread = threading.Thread(
                target=_read_stream, args=(channels, write, stop), name="console-mux", daemon=True
            )
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join(timeout=1.0)

    def _await_winner(
        self, winners: Any, processes: list[mp.Process]
    ) -> tuple[dict[str, Any] | None, bool]:
        while not self.cancel_event.is_set():
            try:
                return winners.get(timeout=0.1), False
            except Empty:
                if not any(process.is_alive() for process in processes):
                    try:
                        return winners.get_nowait(), False
                    except Empty:
                        return None, self.cancel_event.is_set()
        return None, True

    def _launch(self, worker: WorkerConfig, winners: Any, channel: Any) -> mp.Process:
        process = self._mp.Process(
            target=_worker_process_main,
            name=worker.worker_id,
            args=(worker, self.cfg.problem_path, winners, self.cancel_event, channel),
        )
        process.start()
        return process

    @staticmethod
    def _stop_processes(processes: list[mp.Process]) -> None:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.kill()
                process.join()

    def _export_winner(self, winner: dict[str, Any]) -> Path:
        result = self.run_dir / "result.tar.gz"
        iteration = Path(winner["artifacts_dir"]) / f"iteration_{winner['iter']}"
        with TemporaryDirectory(prefix=".pack-", dir=self.run_dir) as staging:
            staged_result = Path(staging) / result.name
            with tarfile.open(staged_result, "w:gz") as archive:
                archive.add(iteration / "code.py", arcname="code.py")
                runs_path = winner.get("runs_dir")
                if runs_path and Path(runs_path).is_dir():
                    archive.add(runs_path, arcname="runs")
            staged_result.replace(result)
        winner_dir = self.orchestrator_dir / "winner"
        winner_dir.mkdir(exist_ok=True)
        (winner_dir / "worker_id.txt").write_text(winner["worker_id"], encoding="utf-8")
        (winner_dir / "iter.txt").write_text(str(winner["iter"]), encoding="utf-8")
        return result

    def run(self) -> ResultSummary:
        if self._completed_run:
            self.cancel_event.clear()
        self._winner_id = None
        channels: dict[str, Any] = {}
        processes: list[mp.Process] = []
        winners = self._mp.Queue(maxsize=1)
        try:
            with self._signal_handlers():
                try:
                    for index in range(self.cfg.workers):
                        config = self._make_worker_cfg(index)
                        channel = None
                        if self.cfg.stream_mode != "none":
                            channel = self._mp.Queue(maxsize=256)
                            channels[config.worker_id] = channel
                        processes.append(self._launch(config, winners, channel))
                    with self._capture_streams(channels):
                        winner, canceled = self._await_winner(winners, processes)
                        if winner is not None:
                            self._winner_id = winner.get("worker_id")
                            self.cancel_event.set()
                            self.logger.info("winner: %s", winner)
                finally:
                    self.cancel_event.set()
                    self._stop_processes(processes)
        finally:
            self._completed_run = True
            for channel in (winners, *channels.values()):
                channel.close()
                channel.join_thread()

        reason = "canceled" if canceled else "no_passing_solution"
        summary = ResultSummary(self.run_dir.name, self._winner_id, None, reason)
        if winner is not None:
            summary.reason = f"pass via {winner.get('validator')} at iter {winner.get('iter')}"
            try:
                summary.artifact_path = str(self._export_winner(winner))
            except Exception as error:
                self.logger.error("packaging failed: %s", error)
                summary.reason = f"packaging_failure: {error}"
        write_json_snapshot(self.orchestrator_dir / "summary.json", asdict(summary))
        return summary
