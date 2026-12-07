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
"""Gradio UI for the hardware-guided kernel optimization pipeline."""

from __future__ import annotations

import sys
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

# Ensure project root is importable when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from zjlab_agent.cli.model_selection import model_key_variable
from zjlab_agent.cli.optimization_progress import LogCapture, stream_optimization
from zjlab_agent.cli.run_credentials import credential_environment
from zjlab_agent.cli.app_launcher import launch_ui, parse_ui_address
from zjlab_agent.cli.optimization_report import optimization_summary, render_round_winners, round_winners
from zjlab_agent.diagnostics.signals.device_catalog import gpu_names
from zjlab_agent.cli.problem_catalog import (
    discover_kernelbench,
    example_sources,
    optimization_examples,
    working_directory_roots,
)


def _discover_problems() -> list[tuple[str, str]]:
    cwd = Path.cwd()
    sibling_checkout = cwd.parent.parent / "KernelBench" / "KernelBench"
    return discover_kernelbench((*working_directory_roots(cwd), sibling_checkout))


_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

_CUSTOM_OPTION = "-- Custom (paste below) --"


_STRATEGY_CHOICES = {
    "Greedy (1 worker)": ("greedy", 1, {"max_no_improvement": 3}),
    "Beam Search (4 workers)": ("beam_search", 4, {"num_top_kernels": 2, "num_bottlenecks": 2}),
}
_DEFAULT_STRATEGY_CHOICE = next(iter(_STRATEGY_CHOICES))


def _strategy_options(choice: str) -> tuple[str, int, dict]:
    strategy, worker_count, options = _STRATEGY_CHOICES.get(choice, _STRATEGY_CHOICES[_DEFAULT_STRATEGY_CHOICE])
    return strategy, worker_count, dict(options)


def _prepare_optimization_run() -> Path:
    root = Path.cwd() / ".optimize"
    root.mkdir(exist_ok=True)
    name = f"optimization_{int(time.time())}"
    run_dir = root / name
    try:
        run_dir.mkdir()
    except FileExistsError:
        run_dir = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=root))
    return run_dir


def run_optimization(
    problem_label: str,
    kernel_code: str,
    test_code: str,
    model_name: str,
    gpu_name: str,
    max_rounds: int,
    high_reasoning: bool,
    platform: str,
    api_key: str | None,
    strategy: str = "greedy",
    num_workers: int = 1,
    strategy_config: dict | None = None,
    problem_file_override: str | None = None,
    log_capture: LogCapture | None = None,
) -> tuple[str, str, str, str | None, str]:
    """Run the optimization pipeline and return (status_md, best_kernel, log, download_path, per_round_html)."""
    from zjlab_agent.optimization.search_session import OptimizationManager

    if not kernel_code or not kernel_code.strip():
        return "**Error:** No kernel code provided.", "", "", None, ""
    if not test_code or not test_code.strip():
        return "**Error:** No test code provided.", "", "", None, ""

    with credential_environment(model_key_variable(model_name), api_key):
        try:
            # Set up run directory
            run_dir = _prepare_optimization_run()
            output_dir = run_dir / "output"
            output_dir.mkdir()

            # Resolve problem file: explicit override > KB label lookup > stub
            if problem_file_override and Path(problem_file_override).exists():
                problem_file = Path(problem_file_override)
            else:
                problem_mapping = {label: path for label, path in _discover_problems()}
                source_problem = problem_mapping.get(problem_label, "")
                if source_problem and Path(source_problem).exists():
                    problem_file = Path(source_problem)
                else:
                    # Write a stub problem file from kernel code context
                    problem_file = run_dir / "problem.py"
                    problem_file.parent.mkdir(parents=True, exist_ok=True)
                    problem_file.write_text(
                        "# Auto-generated problem stub\n"
                        "import torch\nimport torch.nn as nn\n\n"
                        "class Model(nn.Module):\n"
                        "    def __init__(self):\n"
                        "        super().__init__()\n"
                        "    def forward(self, x):\n"
                        "        return x\n",
                        encoding="utf-8",
                    )

            # Set up log capture on the OptimizationManager logger
            if log_capture is None:
                log_capture = LogCapture()
            log_capture.metadata["log_dir"] = str(run_dir)

            manager = OptimizationManager(
                strategy=strategy,
                num_workers=num_workers,
                max_rounds=max_rounds,
                log_dir=run_dir,
                strategy_config=strategy_config,
                openai_model=model_name,
                high_reasoning_effort=high_reasoning,
                gpu_name=gpu_name,
                target_platform=platform,
                log_stream=log_capture,
            )

            result = manager.run_optimization(
                initial_kernel=kernel_code,
                problem_file=problem_file,
                test_code=test_code,
            )

            status_md = optimization_summary(result, strategy, num_workers)
            round_html = render_round_winners(round_winners(getattr(manager, "database", None)))

            # Save best kernel for download
            best_kernel = result.get("kernel_code") or ""
            download_path = None
            if best_kernel:
                best_file = output_dir / "best_kernel.py"
                best_file.write_text(best_kernel, encoding="utf-8")
                download_path = str(best_file)

            log_text = log_capture.getvalue()
            return status_md, best_kernel, log_text, download_path, round_html

        except Exception as e:
            tb = traceback.format_exc()
            return f"## Error\n\n```\n{e}\n```\n\n```\n{tb}\n```", "", "", None, ""


def build_interface() -> gr.Blocks:
    from utils.providers.models import _get_model_name_to_config

    bundled_examples = optimization_examples(_EXAMPLES_DIR)
    examples = dict(bundled_examples)
    input_choices = [label for label, _ in bundled_examples] + [_CUSTOM_OPTION]
    default_input = input_choices[0]
    default_kernel, default_test = example_sources(examples.get(default_input))

    model_names = sorted(_get_model_name_to_config().keys()) or ["gpt-5"]
    default_model = "gpt-5" if "gpt-5" in model_names else model_names[0]

    gpu_choices = gpu_names()
    default_gpu = gpu_choices[0] if gpu_choices else ""

    with gr.Blocks(
        title="ZJlabAgent — Optimization UI",
        theme=gr.themes.Soft(),
        css=".worker-log textarea { background-color: #f5f5f5 !important; }",
    ) as app:
        gr.Markdown(
            "# ZJlabAgent — Kernel Optimization\n\n"
            "Hardware-guided optimization: NCU profiling, roofline analysis, "
            "LLM bottleneck diagnosis, and iterative refinement.\n\n"
            "We have prepared **three examples** to get started — pick one "
            "from the dropdown, or paste your own kernel and test code.\n\n"
            "**Note:** 5 rounds of optimization can take about 30 minutes."
        )

        with gr.Row():
            # Left column: configuration
            with gr.Column(scale=1):
                gr.Markdown("## Configuration")

                api_key_input = gr.Textbox(
                    label="API Key (optional)",
                    placeholder="sk-... or sk-ant-...",
                    type="password",
                    value="",
                    info="Session-only. Uses env var from .env if empty.",
                )

                input_dropdown = gr.Dropdown(
                    choices=input_choices,
                    label="Input Source",
                    value=default_input,
                    interactive=True,
                    info="Pick an example to get started, or select Custom to paste your own.",
                )

                kernel_input = gr.Textbox(
                    label="Kernel Code",
                    placeholder="Paste a verified Triton kernel here...",
                    lines=12,
                    max_lines=30,
                    value=default_kernel,
                )

                test_input = gr.Textbox(
                    label="Test Code",
                    placeholder="Paste test code here...",
                    lines=8,
                    max_lines=20,
                    value=default_test,
                )

                model_dropdown = gr.Dropdown(
                    choices=model_names,
                    label="Model",
                    value=default_model,
                    interactive=True,
                )

                strategy_radio = gr.Radio(
                    choices=list(_STRATEGY_CHOICES),
                    value=_DEFAULT_STRATEGY_CHOICE,
                    label="Search Strategy",
                )

                gpu_dropdown = gr.Dropdown(
                    choices=gpu_choices,
                    label="GPU",
                    value=default_gpu,
                    interactive=True,
                    info="Select the GPU on your machine.",
                )

                max_rounds_slider = gr.Slider(
                    1, 10, value=5, step=1, label="Max Optimization Rounds"
                )

                high_reasoning_cb = gr.Checkbox(
                    label="High Reasoning Effort",
                    value=True,
                    info="Use high reasoning for better quality (o4-mini/o3 series).",
                )

                optimize_button = gr.Button("Optimize Kernel", variant="primary")

            # Right column: results with tabs
            with gr.Column(scale=2):
                gr.Markdown("## Results")

                status_output = gr.Markdown(
                    value="*Ready — select a problem and paste a kernel to optimize.*"
                )

                with gr.Tab("Log"):
                    manager_log_output = gr.Textbox(
                        label="Manager",
                        interactive=False,
                        lines=8,
                        max_lines=20,
                    )
                    with gr.Row():
                        with gr.Column() as w0_col:
                            w0_log = gr.Textbox(
                                label="Worker 0",
                                interactive=False,
                                lines=18,
                                max_lines=40,
                                elem_classes=["worker-log"],
                            )
                        with gr.Column(visible=False) as w1_col:
                            w1_log = gr.Textbox(
                                label="Worker 1",
                                interactive=False,
                                lines=18,
                                max_lines=40,
                                elem_classes=["worker-log"],
                            )
                        with gr.Column(visible=False) as w2_col:
                            w2_log = gr.Textbox(
                                label="Worker 2",
                                interactive=False,
                                lines=18,
                                max_lines=40,
                                elem_classes=["worker-log"],
                            )
                        with gr.Column(visible=False) as w3_col:
                            w3_log = gr.Textbox(
                                label="Worker 3",
                                interactive=False,
                                lines=18,
                                max_lines=40,
                                elem_classes=["worker-log"],
                            )

                with gr.Tab("Best Kernel"):
                    kernel_output = gr.Code(
                        label="Optimized Kernel",
                        language="python",
                        interactive=False,
                        lines=25,
                    )
                    per_round_html = gr.HTML(
                        value="",
                        label="Per-Round Results",
                    )

                with gr.Tab("Download"):
                    download_output = gr.File(
                        label="Download best kernel",
                        interactive=False,
                    )

        def on_input_selected(label: str) -> tuple[str, str]:
            return example_sources(examples.get(label))

        input_dropdown.change(
            fn=on_input_selected,
            inputs=input_dropdown,
            outputs=[kernel_input, test_input],
        )

        # Toggle worker column visibility based on strategy
        def on_strategy_change(choice: str):
            _, count, _ = _strategy_options(choice)
            return tuple(gr.update(visible=index < count) for index in range(4))

        strategy_radio.change(
            fn=on_strategy_change,
            inputs=strategy_radio,
            outputs=[w0_col, w1_col, w2_col, w3_col],
        )

        def on_optimize(
            input_label: str,
            kernel_code: str,
            test_code: str,
            model_name: str,
            strategy_choice: str,
            gpu_name: str,
            max_rounds: int,
            high_reasoning: bool,
            api_key: str | None,
        ):
            strategy, num_workers, strategy_config = _strategy_options(strategy_choice)

            # Resolve problem_label and problem_file_override from input source
            problem_label = ""
            problem_file_override = None
            if input_label.startswith("KB: "):
                problem_label = input_label[4:]
            elif input_label in examples:
                problem_file_override = str(
                    examples[input_label] / "problem.py"
                )

            capture = LogCapture()
            rounds = int(max_rounds)
            run = partial(
                run_optimization,
                problem_label=problem_label,
                kernel_code=kernel_code,
                test_code=test_code,
                model_name=model_name,
                gpu_name=gpu_name,
                max_rounds=rounds,
                high_reasoning=high_reasoning,
                platform="cuda",
                api_key=api_key,
                strategy=strategy,
                num_workers=num_workers,
                strategy_config=strategy_config,
                problem_file_override=problem_file_override,
                log_capture=capture,
            )
            yield from stream_optimization(run, capture, rounds)

        optimize_button.click(
            fn=on_optimize,
            inputs=[
                input_dropdown,
                kernel_input,
                test_input,
                model_dropdown,
                strategy_radio,
                gpu_dropdown,
                max_rounds_slider,
                high_reasoning_cb,
                api_key_input,
            ],
            outputs=[
                status_output,
                kernel_output,
                manager_log_output,
                w0_log,
                w1_log,
                w2_log,
                w3_log,
                download_output,
                per_round_html,
            ],
            show_progress="hidden",
        )

    return app


def main() -> None:
    address = parse_ui_address("Optimization UI", 8088)
    load_dotenv()
    app = build_interface()
    print("Starting Optimization UI...")
    launch_ui(app, address.host, address.port)


if __name__ == "__main__":
    main()
