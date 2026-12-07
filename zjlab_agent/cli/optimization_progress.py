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
"""Read optimization logs and present the live console state."""

from __future__ import annotations

import re
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from io import SEEK_END, StringIO
from pathlib import Path
from typing import TextIO


def _read_since(stream: TextIO, offset: int) -> tuple[str, int]:
    stream.seek(offset)
    return stream.read(), stream.tell()


class LogCapture:
    """Thread-safe stream-like object that captures log messages."""

    def __init__(self) -> None:
        self._stream = StringIO()
        self._lock = threading.Lock()
        self._read_offset = 0
        self.metadata: dict[str, str] = {}

    def write(self, msg: str) -> int:
        with self._lock:
            self._stream.seek(0, SEEK_END)
            return self._stream.write(msg)

    def flush(self) -> None:
        with self._lock:
            self._stream.flush()

    def getvalue(self) -> str:
        with self._lock:
            return self._stream.getvalue()

    def get_new_lines(self) -> str:
        """Return log content appended since the last call."""
        with self._lock:
            text, self._read_offset = _read_since(self._stream, self._read_offset)
            return text


# Patterns matched against the *message* portion of each log line (after the
# ``asctime - LEVEL - `` prefix).  Order matters: first match wins per line.
_LOG_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Round boundary
    (re.compile(r"ROUND\s+(\d+)/(\d+)"), "round"),
    # Orchestrator phase transitions (exact prefixes to avoid duplicates)
    (re.compile(r"\[\d+\] Profiling current kernel with NCU"), "phase_profile"),
    (re.compile(r"\[\d+\] Analyzing bottleneck"), "phase_analyze"),
    (re.compile(r"\[\d+\] Using pre-computed bottleneck"), "phase_analyze"),
    (re.compile(r"\[\d+\] Generating optimized kernel"), "phase_generate"),
    (re.compile(r"\[\d+\] Verifying correctness"), "phase_verify"),
    # Verification result
    (re.compile(r"\[\d+\].*Correctness check passed"), "verify_pass"),
    (re.compile(r"\[\d+\].*Correctness check failed"), "verify_fail"),
    # Performance results
    (
        re.compile(r"NEW BEST RUNTIME.*?(\d+\.?\d*)\s*ms.*?speedup:\s*(\d+\.?\d*)x"),
        "new_best",
    ),
    (
        re.compile(
            r"\[\d+\] No improvement:\s*(\d+\.?\d*)\s*ms.*?best\s+(\d+\.?\d*)\s*ms"
        ),
        "no_improve",
    ),
    # Manager-level baselines (must precede worker-level "Baseline time:")
    (re.compile(r"PyTorch baseline:\s*(\d+\.?\d*)ms"), "pytorch_eager"),
    (re.compile(r"PyTorch compile baseline:\s*(\d+\.?\d*)ms"), "pytorch_compile"),
    (re.compile(r"Initial kernel time:\s*(\d+\.?\d*)ms"), "initial_kernel_time"),
    (re.compile(r"Speedup vs initial kernel:\s*(\d+\.?\d*)x"), "final_speedup_initial"),
    (re.compile(r"Speedup vs PyTorch eager:\s*(\d+\.?\d*)x"), "final_speedup_pytorch"),
    # Worker-level baseline
    (re.compile(r"Baseline time:\s*(\d+\.?\d*)\s*ms"), "baseline"),
    (re.compile(r"Using known kernel time:\s*(\d+\.?\d*)\s*ms"), "baseline"),
    # Roofline / SOL (orchestrator-level, has "-bound" context)
    (re.compile(r"Baseline SOL:\s*(\d+\.?\d*)%.*?(\w+)-bound"), "baseline_sol"),
    (re.compile(r"\[\d+\] Roofline.*?(\w+)-bound.*?(\d+\.?\d*)% SOL"), "roofline"),
    # Per-round best from manager
    (re.compile(r"Round (\d+) best: worker (\d+) at (\d+\.?\d*) ms"), "round_best"),
    (re.compile(r"Round (\d+): no successful workers"), "round_no_success"),
    # Early termination
    (re.compile(r"\[\d+\].*Early termination:\s*(.+)"), "early_stop"),
    # Final summary
    (re.compile(r"OPTIMIZATION COMPLETE"), "done"),
    (re.compile(r"Speedup vs baseline:\s*(\d+\.?\d*)x"), "final_speedup"),
    # Errors
    (re.compile(r"timeout|timed?\s*out", re.IGNORECASE), "error"),
    (re.compile(r"LLM.*?failed", re.IGNORECASE), "error"),
]

_WORKER_DIR = re.compile(r"w(\d+)")
_TIMESTAMP = re.compile(r"(\d{2}:\d{2}:\d{2})")
_ROUND = re.compile(r"Round (\d+/\d+)")
_BEST = re.compile(r"NEW BEST: (.+)")
_PHASES = ("Profiling", "Analyzing", "Generating", "Verifying")

_DISPLAY = {
    "phase_profile": "  Profiling kernel (NCU)...",
    "phase_analyze": "  Analyzing bottleneck...",
    "phase_generate": "  Generating optimized kernel...",
    "phase_verify": "  Verifying correctness...",
    "verify_pass": "  Correctness: PASSED",
    "verify_fail": "  Correctness: FAILED",
    "no_improve": "  No improvement ({} ms, best {} ms)",
    "pytorch_eager": "PyTorch eager baseline: {} ms",
    "pytorch_compile": "PyTorch compile baseline: {} ms",
    "initial_kernel_time": "Initial kernel: {} ms",
    "final_speedup_initial": "  Speedup vs initial kernel: {}x",
    "final_speedup_pytorch": "  Speedup vs PyTorch eager: {}x",
    "baseline": "  Worker baseline: {} ms",
    "baseline_sol": "Baseline SOL: {}% ({}-bound)",
    "roofline": "  Roofline: {}-bound, {}% SOL",
    "round_best": "  Round {} winner: worker {} at {} ms",
    "round_no_success": "  Round {}: no successful workers",
    "final_speedup": "  Final speedup: {}x",
}


def format_log_status(raw_lines: str, manager_round: str = "") -> str:
    """Render the first recognized event on each console log line."""
    status = []
    for line in raw_lines.splitlines():
        timestamp = _TIMESTAMP.search(line)
        prefix = f"[{timestamp[1]}] " if timestamp else ""
        for pattern, kind in _LOG_PATTERNS:
            match = pattern.search(line)
            if match:
                status.append(_event_line(prefix, kind, match, manager_round))
                break
    return "\n".join(status)


def _event_line(prefix: str, kind: str, match: re.Match[str], manager_round: str) -> str:
    if kind == "round":
        return f"\n{prefix}=== Round {manager_round or f'{match[1]}/{match[2]}'} ==="
    if kind == "done":
        return f"\n{prefix}OPTIMIZATION COMPLETE"
    if kind == "new_best":
        time_ms, speed = match.groups()
        ratio = float(speed)
        if ratio > 1.0:
            return f"{prefix}  🎉 SPEEDUP {ratio:.2f}x — NEW BEST: {time_ms} ms"
        return f"{prefix}  NEW BEST: {time_ms} ms (speedup {speed}x)"
    if kind == "early_stop":
        return f"{prefix}  Early stop: {match[1].strip()}"
    if kind == "error":
        return f"{prefix}  [ERROR] {match[0]}"
    return prefix + _DISPLAY[kind].format(*match.groups())


def _complete_lines(text: str, *, final: bool) -> tuple[str, str]:
    if final:
        return text, ""
    complete, newline, pending = text.rpartition("\n")
    return complete + newline, pending


def tail_worker_logs(
    log_dir: str, offsets: dict[str, int], *,
    pending: dict[str, str] | None = None, final: bool = False,
) -> dict[int, str]:
    """Read worker logs and optionally buffer unfinished lines per file."""
    per_worker: dict[int, list[str]] = {}
    workers = Path(log_dir) / "workers"
    paths = set(workers.glob("w*/r*/logs/*.log"))
    if final and pending:
        paths.update(Path(path) for path in pending)
    for path in sorted(paths):
        key = str(path)
        worker_name = path.relative_to(workers).parts[0]
        match = _WORKER_DIR.fullmatch(worker_name)
        worker = int(match[1]) if match else 0
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                text, offsets[key] = _read_since(stream, offsets.get(key, 0))
        except OSError:
            if not final:
                continue
            text = ""
        if pending is not None:
            text, unfinished = _complete_lines(pending.pop(key, "") + text, final=final)
            if unfinished:
                pending[key] = unfinished
        if text:
            per_worker.setdefault(worker, []).append(text)
    return {worker: "".join(parts) for worker, parts in per_worker.items()}


class OptimizationProgress:
    """Collect and render the run's manager log, worker logs and current status."""

    def __init__(self, capture: LogCapture):
        self._capture = capture
        self._manager_logs: list[str] = []
        self._worker_logs: dict[int, list[str]] = {}
        self._offsets: dict[str, int] = {}
        self._manager_pending = ""
        self._worker_pending: dict[str, str] = {}
        self._round = ""
        self._phase = ""
        self._best = ""

    def poll(self, *, final: bool = False) -> None:
        raw = self._manager_pending + self._capture.get_new_lines()
        text, self._manager_pending = _complete_lines(raw, final=final)
        parsed = format_log_status(text)
        if parsed:
            self._manager_logs.append(parsed)
        for line in parsed.splitlines():
            if match := _ROUND.search(line):
                self._round = match[1]
                self._phase = ""
            for phase in _PHASES:
                if phase in line:
                    self._phase = phase.lower()
            if match := _BEST.search(line):
                self._best = match[1]

        directory = self._capture.metadata.get("log_dir")
        if directory:
            new_logs = tail_worker_logs(
                directory, self._offsets, pending=self._worker_pending, final=final,
            )
            for worker, raw in new_logs.items():
                parsed = format_log_status(raw, self._round)
                if parsed:
                    self._worker_logs.setdefault(worker, []).append(parsed)

    def status(self) -> str:
        parts = ["**Optimizing…**"]
        if self._round:
            parts.append(f"Round {self._round}")
        if self._phase:
            parts.append(f"({self._phase})")
        if self._best:
            parts.append(f"| Best so far: {self._best}")
        return " ".join(parts)

    def use_raw_log(self, raw: str) -> None:
        if not self._manager_logs:
            self._manager_logs.append(raw)

    def output(
        self, status: str, kernel: str, download: str | None, *, round_html: str = ""
    ) -> tuple[str, str, str, str, str, str, str, str | None, str]:
        manager = "\n".join(self._manager_logs).rstrip()
        workers = ["\n".join(self._worker_logs.get(worker, ())).rstrip() for worker in range(4)]
        return status, kernel, manager, *workers, download, round_html


OptimizationResult = tuple[str, str, str, str | None, str]
ConsoleUpdate = tuple[str, str, str, str, str, str, str, str | None, str]


def stream_optimization(
    run: Callable[[], OptimizationResult], capture: LogCapture, max_rounds: int
) -> Iterator[ConsoleUpdate]:
    """Stream live logs until the worker returns or reaches the console deadline."""
    outcome: Future[OptimizationResult] = Future()

    def complete() -> None:
        try:
            outcome.set_result(run())
        except BaseException as error:
            outcome.set_exception(error)

    worker = threading.Thread(target=complete, daemon=True)
    worker.start()
    progress = OptimizationProgress(capture)
    deadline = time.monotonic() + max_rounds * 1800 + 600
    while worker.is_alive():
        worker.join(timeout=2)
        progress.poll()
        yield progress.output(progress.status(), "", None)
        if time.monotonic() > deadline:
            outcome_error = TimeoutError("Optimization exceeded maximum wall time")
            break
    else:
        outcome_error = outcome.exception()

    progress.poll(final=True)
    if outcome_error is not None:
        details = "".join(traceback.format_exception(outcome_error))
        yield progress.output(f"## Error\n\n```\n{outcome_error}\n```\n\n```\n{details}\n```", "", None)
        return
    status, kernel, raw_log, download, round_html = outcome.result()
    progress.use_raw_log(raw_log)
    yield progress.output(status, kernel, download, round_html=round_html)
