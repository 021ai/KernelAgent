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

"""Render optimization outcomes and per-round winners for the console."""

from html import escape

from zjlab_agent.optimization.search.archive.models import program_runtime


def round_winners(database) -> dict[int, dict]:
    winners = {}
    try:
        for entry in database.get_all():
            generation = entry.generation
            if generation is None or generation < 1:
                continue
            current = winners.get(generation)
            measured = program_runtime(entry)
            if current is None or measured < current["time_ms"]:
                winners[generation] = {
                    "time_ms": measured,
                    "program_id": entry.program_id,
                    "kernel_code": entry.kernel_code,
                }
    except Exception:
        pass
    return winners


def optimization_summary(result: dict, strategy: str, num_workers: int) -> str:
    if not result.get("success"):
        error = result.get("error") or "No improvement found."
        return f"## Optimization Failed\n\n{error}"

    unavailable = float("inf")
    best = result.get("best_time_ms", 0)
    initial = result.get("initial_kernel_time_ms", unavailable)
    top_kernels = result.get("top_kernels", [])
    strategy_label = (
        f"Beam Search ({num_workers} workers)"
        if strategy == "beam_search"
        else f"Greedy ({num_workers} worker)"
    )

    rows = [("Best Time", f"{best:.4f} ms")]
    for label, measured in (
        ("Initial Kernel", initial),
        ("PyTorch Eager", result.get("pytorch_baseline_ms", unavailable)),
        ("PyTorch Compile", result.get("pytorch_compile_ms", unavailable)),
    ):
        if measured != unavailable:
            rows.append((label, f"{measured:.4f} ms"))
    if initial != unavailable and best > 0:
        rows.append(("Speedup vs Initial", f"{initial / best:.2f}x"))
    rows.extend((("Rounds", result.get("total_rounds", 0)), ("Strategy", strategy_label)))
    if len(top_kernels) > 1:
        rows.append(("Top Kernels", f"{len(top_kernels)} found"))

    output = ["## Optimization Complete", "", "| Metric | Value |", "|---|---|"]
    output.extend(f"| {key} | {value} |" for key, value in rows)
    if len(top_kernels) > 1:
        output.extend(("", "### Top Kernels", "| # | Time (ms) | Generation |", "|---|---|---|"))
        output.extend(
            f"| {index} | {item['time_ms']:.4f} | {item.get('generation', '-')} |"
            for index, item in enumerate(top_kernels, 1)
        )
    return "\n".join(output) + "\n"


def render_round_winners(winners: dict[int, dict]) -> str:
    if not winners:
        return ""
    rounds = sorted(winners)
    output = ["<h3>Per-Round Results</h3>"]
    for number in rounds:
        entry = winners[number]
        duration = entry.get("time_ms", float("inf"))
        program_id = escape(str(entry.get("program_id", "?")))
        open_section = " open" if number == rounds[-1] else ""
        output.extend((
            f"<details{open_section}>",
            f"<summary>Round {number}: {duration:.4f} ms (ID: {program_id})</summary>",
        ))
        code = entry.get("kernel_code", "")
        if code:
            lines = code.splitlines()
            preview = lines[:30]
            if len(lines) > 30:
                preview.append("# ... (truncated)")
            code_text = escape("\n".join(preview))
            output.append(f"<pre><code>{code_text}</code></pre>")
        output.append("</details>")
    return "\n".join(output)
