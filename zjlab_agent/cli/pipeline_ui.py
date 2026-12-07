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
"""Gradio UI for the end-to-end pipeline (extract → dispatch → compose)."""

from __future__ import annotations

import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path


import gradio as gr
from dotenv import load_dotenv
from zjlab_agent.targets.devices import get_platform_choices
from zjlab_agent.targets.backends import get_kernel_backend_choices

# Ensure project root is importable when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from zjlab_agent.artifacts.files import read_text_prefix, zip_from_directory
from zjlab_agent.cli.run_credentials import credential_environment
from zjlab_agent.cli.app_launcher import ConsoleValues, console_values, launch_ui, parse_ui_address
from zjlab_agent.cli.problem_catalog import discover_kernelbench, working_directory_roots
from zjlab_agent.cli.problem_sources import prepare_pipeline_problem
from zjlab_agent.fusion.config import PipelineOptions


def _zip_dir(src_dir: Path, zip_path: Path) -> Path | None:
    try:
        return zip_from_directory(src_dir, zip_path)
    except Exception:
        return None


def _read_text_bounded(p: Path, max_bytes: int = 512 * 1024) -> str:
    try:
        text, _ = read_text_prefix(p, max_bytes)
    except OSError:
        return ""
    return text


@dataclass
class PipelineArtifacts:
    status_md: str
    details_md: str
    code_text: str
    run_info_md: str
    zip_path: Path | None

    def console_values(self) -> ConsoleValues:
        return console_values(self.status_md, self.details_md, self.code_text, self.run_info_md, self.zip_path)


def _pipeline_artifacts(
    result: dict, problem_file: Path, elapsed: float, *, verify: bool, routed: bool,
) -> PipelineArtifacts:
    run_dir = Path(result.get("run_dir", ".")).resolve()
    composition = result.get("composition", {}) or {}
    composed_path = Path(composition.get("composed_path", ""))
    code = _read_text_bounded(composed_path)
    passed = composition.get("verify_passed", False) if verify else True
    if routed:
        success, failure = (
            "✅ **Success (Fuser route)** PASS",
            "❌ **Fuser route completed with verification failure**",
        )
    else:
        success, failure = "✅ **Success!** PASS", "❌ **Pipeline completed with verification failure**"
    status = f"{success if passed else failure} — elapsed {elapsed:.2f}s"
    details = [
        "## Pipeline Outputs",
        f"- Run dir: `{run_dir}`",
        f"- Problem file: `{problem_file}`",
        f"- Subgraphs: `{result.get('subgraphs', '')}`",
        f"- Kernels summary: `{result.get('kernels_summary', '')}`",
        f"- Composed: `{composed_path}`",
    ]
    run_info = ["## 📁 Run Information"]
    if routed:
        run_info.append("- Route: Fuser")
    run_info.extend((
        f"- Run directory: `{run_dir}`",
        f"- Compose rounds: {composition.get('rounds', 1)}",
    ))
    if verify:
        details.extend((
            f"- Verify rc: {composition.get('verify_rc')} — validator: {composition.get('validator')}",
            f"- Stdout: `{composition.get('stdout_path', '')}`",
            f"- Stderr: `{composition.get('stderr_path', '')}`",
        ))
        run_info.append(f"- Result: {'PASS' if passed else 'FAIL'}")
    compose_dir = run_dir / "compose_out"
    zip_path = _zip_dir(compose_dir, run_dir / "compose_artifacts.zip") if compose_dir.exists() else None
    return PipelineArtifacts(status, "\n".join(details), code, "\n".join(run_info), zip_path)


def _pipeline_problem_error(message: str) -> PipelineArtifacts:
    return PipelineArtifacts(message, "*No details.*", "", "", None)


def run_pipeline_ui(
    problem_path: str,
    problem_description: str,
    extract_model: str,
    dispatch_model: str,
    compose_model: str,
    dispatch_jobs: str,
    workers: int,
    max_iters: int,
    llm_timeout_s: int,
    run_timeout_s: int,
    compose_max_iters: int,
    verify: bool,
    auto_route: bool = False,
    router_model: str | None = None,
    router_high_reasoning: bool = True,
    user_api_key: str | None = None,
    target_platform: str = "cuda",
    kernel_backend: str = "triton",
) -> PipelineArtifacts:
    from zjlab_agent.fusion.routing import AutoKernelRouter
    from zjlab_agent.fusion.stages.pipeline import run_pipeline

    if not problem_path and not problem_description.strip():
        return _pipeline_problem_error("❌ Select a problem or provide a description.")

    with credential_environment("OPENAI_API_KEY", user_api_key) as effective_key:
        if not effective_key:
            return _pipeline_problem_error("❌ Provide an OpenAI API key (UI input or environment variable).")

        start_time = time.time()
        try:
            # If a description is provided, synthesize or accept as code
            problem_file: Path
            if problem_description.strip():
                try:
                    problem_file = prepare_pipeline_problem(
                        problem_description, extract_model
                    )
                except Exception as e:
                    return _pipeline_problem_error(f"❌ Failed to use description: {e}")
            else:
                problem_file = Path(problem_path)

            options = PipelineOptions(
                extract_model, dispatch_model, compose_model, workers, max_iters,
                llm_timeout_s, run_timeout_s, compose_max_iters, verify, dispatch_jobs,
            )
            pipeline_options = {
                **options.pipeline_arguments(),
                "target_platform": target_platform,
                "kernel_backend": kernel_backend,
            }
            # If auto-router enabled, let the router decide between ZJlabAgent and Fuser pipeline
            if auto_route:
                router = AutoKernelRouter(
                    ka_model=None,  # use env default unless a KA-specific UI control is added
                    ka_num_workers=workers,
                    ka_max_rounds=10,
                    ka_high_reasoning=True,
                    router_model=router_model or "gpt-5",
                    router_high_reasoning=router_high_reasoning,
                    allow_fallback=True,
                    **{**pipeline_options, "dispatch_jobs": dispatch_jobs or "1"},
                )
                rr = router.solve(problem_file)
                elapsed = time.time() - start_time

                # Build artifacts from router result
                if rr.route == "kernelagent":
                    status = (
                        "✅ **Success (ZJlabAgent route)**"
                        if rr.success
                        else "❌ **ZJlabAgent route failed**"
                    ) + f" — elapsed {elapsed:.2f}s"
                    details_lines = [
                        "## Router Result",
                        f"- Route: `{rr.route}`",
                        f"- Success: `{rr.success}`",
                    ]
                    det = rr.details or {}
                    if det:
                        for k in ["worker_id", "rounds", "session_dir", "message"]:
                            if k in det and det[k] is not None:
                                details_lines.append(f"- {k}: `{det[k]}`")
                    details_md = "\n".join(details_lines)
                    code_text = (
                        rr.kernel_code
                        if isinstance(rr.kernel_code, str)
                        else json.dumps(rr.kernel_code, indent=2, default=str)
                        if rr.kernel_code is not None
                        else ""
                    )
                    run_info_md = "## 📁 Run Information\n- Route: ZJlabAgent"
                    return PipelineArtifacts(
                        status_md=status,
                        details_md=details_md,
                        code_text=code_text,
                        run_info_md=run_info_md,
                        zip_path=None,
                    )
                return _pipeline_artifacts(
                    rr.details or {}, problem_file, time.time() - start_time, verify=verify, routed=True,
                )

            result = run_pipeline(
                problem_path=problem_file, out_root=None, **pipeline_options,
            )
            return _pipeline_artifacts(
                result, problem_file, time.time() - start_time, verify=verify, routed=False,
            )
        except Exception:
            elapsed = time.time() - start_time
            tb = traceback.format_exc()
            status = "❌ **Error during pipeline run**"
            details_md = f"""```
    {tb}
    ```"""
            run_info_md = f"- Runtime: {elapsed:.2f}s"
            return PipelineArtifacts(
                status_md=status,
                details_md=details_md,
                code_text="",
                run_info_md=run_info_md,
                zip_path=None,
            )


class PipelineUI:
    def __init__(self) -> None:
        load_dotenv()
        roots = working_directory_roots(Path.cwd())
        for root in roots:
            print(root, file=sys.stderr)
        self.problem_choices = discover_kernelbench(roots)

        control_flow_path = (
            Path(__file__).resolve().parents[3]
            / "external"
            / "control_flow.py"
        )
        if control_flow_path.exists():
            self.problem_choices.append(
                ("external/control_flow.py", str(control_flow_path))
            )

        self._problem_paths = dict(self.problem_choices)

    def problem_path(self, label: str | None) -> str:
        return self._problem_paths.get(label, "")

    def run(
        self,
        selected_problem_label: str,
        problem_description: str,
        extract_model: str,
        dispatch_model: str,
        compose_model: str,
        dispatch_jobs: str,
        auto_route: bool,
        router_model: str,
        router_high_reasoning: bool,
        workers: int,
        max_iters: int,
        llm_timeout: int,
        run_timeout: int,
        compose_max_iters: int,
        verify: bool,
        user_api_key: str | None,
        target_platform: str = "cuda",
        kernel_backend: str = "triton",
    ) -> tuple[str, str, str, str, str | None]:
        arts = run_pipeline_ui(
            problem_path=self.problem_path(selected_problem_label),
            problem_description=problem_description,
            extract_model=extract_model,
            dispatch_model=dispatch_model,
            compose_model=compose_model,
            dispatch_jobs=dispatch_jobs,
            workers=workers,
            max_iters=max_iters,
            llm_timeout_s=llm_timeout,
            run_timeout_s=run_timeout,
            compose_max_iters=compose_max_iters,
            verify=verify,
            auto_route=auto_route,
            router_model=router_model,
            router_high_reasoning=router_high_reasoning,
            user_api_key=user_api_key,
            target_platform=target_platform,
            kernel_backend=kernel_backend,
        )
        return arts.console_values()


def build_interface() -> gr.Blocks:
    from utils.providers.models import _get_model_name_to_config

    ui = PipelineUI()
    default_problem = ui.problem_choices[0][0] if ui.problem_choices else ""
    default_problem_path = ui.problem_choices[0][1] if ui.problem_choices else ""

    with gr.Blocks(title="ZJlabAgent — Pipeline UI", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
# ZJlabAgent — End-to-End Pipeline

Run the extract → dispatch → compose pipeline on KernelBench problems and download composed artifacts.
""")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Configuration")

                api_key_input = gr.Textbox(
                    label="🔑 OpenAI API Key (optional)",
                    placeholder="sk-...",
                    type="password",
                    value="",
                )

                problem_dropdown = gr.Dropdown(
                    choices=[label for label, _ in ui.problem_choices],
                    label="📁 KernelBench Problem",
                    value=default_problem,
                    interactive=True,
                )

                problem_path_display = gr.Textbox(
                    label="Selected problem path",
                    value=default_problem_path,
                    interactive=False,
                )

                problem_dropdown.change(
                    fn=ui.problem_path,
                    inputs=problem_dropdown,
                    outputs=problem_path_display,
                )

                problem_desc_input = gr.Textbox(
                    label="Override problem description (optional)",
                    placeholder="Paste KernelBench-style Python problem file or a natural language description to synthesize one.",
                    lines=12,
                )

                # Model selectors
                openai_extract_models = ["gpt-5", "o4-mini"]
                registry_models = sorted(list(_get_model_name_to_config().keys())) or [
                    "gpt-5",
                    "o4-mini",
                ]
                with gr.Row():
                    extract_model_in = gr.Dropdown(
                        choices=openai_extract_models,
                        label="Extract model (OpenAI only)",
                        value="gpt-5",
                        interactive=True,
                    )
                    dispatch_model_in = gr.Dropdown(
                        choices=registry_models,
                        label="Dispatch model",
                        value="gpt-5"
                        if "gpt-5" in registry_models
                        else registry_models[0],
                        interactive=True,
                    )
                    compose_model_in = gr.Dropdown(
                        choices=registry_models,
                        label="Compose model",
                        value="gpt-5"
                        if "gpt-5" in registry_models
                        else registry_models[0],
                        interactive=True,
                    )
                # Auto-router controls
                with gr.Row():
                    auto_route_cb = gr.Checkbox(
                        label="🔀 Auto-route (ZJlabAgent vs Fuser)", value=True
                    )
                    router_model_in = gr.Dropdown(
                        choices=registry_models,
                        label="Router model",
                        value="gpt-5"
                        if "gpt-5" in registry_models
                        else registry_models[0],
                        interactive=True,
                    )
                    router_high_reasoning_cb = gr.Checkbox(
                        label="Router high reasoning", value=True
                    )

                # Dispatcher jobs (supports 'auto')
                dispatch_jobs_in = gr.Dropdown(
                    choices=["1", "2", "3", "4", "8", "auto"],
                    value="1",
                    label="Parallel dispatcher jobs",
                    interactive=True,
                    info="Use 'auto' to match subgraph count",
                )

                workers_slider = gr.Slider(
                    1,
                    8,
                    value=4,
                    step=1,
                    label="Workers (extract/dispatch; used for KA if auto-route)",
                )
                max_iters_slider = gr.Slider(
                    1, 20, value=5, step=1, label="Extract max iterations"
                )
                llm_timeout_slider = gr.Slider(
                    60, 7200, value=1800, step=60, label="LLM timeout (s)"
                )
                run_timeout_slider = gr.Slider(
                    60, 7200, value=1800, step=60, label="Run timeout (s)"
                )
                compose_iters_slider = gr.Slider(
                    1, 10, value=5, step=1, label="Compose max refinement rounds"
                )
                verify_checkbox = gr.Checkbox(
                    label="Verify composed kernel", value=True
                )
                platform_dropdown = gr.Dropdown(
                    choices=get_platform_choices(),
                    label="Target Platform",
                    value="cuda",
                    info="CUDA for NVIDIA GPUs, MUSA for Moore Threads, XPU for Intel GPUs",
                )
                backend_dropdown = gr.Dropdown(
                    choices=get_kernel_backend_choices(),
                    label="Kernel Backend",
                    value="triton",
                    info="Triton is the default; native MUSA requires target platform MUSA.",
                )

                run_button = gr.Button("🚀 Run Pipeline", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("## Results")
                status_out = gr.Markdown(value="*Awaiting run...*")
                details_out = gr.Markdown(value="")
                code_out = gr.Code(language="python", value="", lines=25)
                run_info_out = gr.Markdown(value="")
                download_out = gr.File(
                    label="Download composed artifacts", interactive=False
                )

        fields = {
            "selected_problem_label": problem_dropdown,
            "problem_description": problem_desc_input,
            "extract_model": extract_model_in,
            "dispatch_model": dispatch_model_in,
            "compose_model": compose_model_in,
            "dispatch_jobs": dispatch_jobs_in,
            "auto_route": auto_route_cb,
            "router_model": router_model_in,
            "router_high_reasoning": router_high_reasoning_cb,
            "workers": workers_slider,
            "max_iters": max_iters_slider,
            "llm_timeout": llm_timeout_slider,
            "run_timeout": run_timeout_slider,
            "compose_max_iters": compose_iters_slider,
            "verify": verify_checkbox,
            "target_platform": platform_dropdown,
            "kernel_backend": backend_dropdown,
            "user_api_key": api_key_input,
        }

        def run_selected_options(*values):
            return ui.run(**dict(zip(fields, values, strict=True)))

        run_button.click(
            fn=run_selected_options,
            inputs=list(fields.values()),
            outputs=[status_out, details_out, code_out, run_info_out, download_out],
            show_progress=True,
        )

    return app


def main() -> None:
    address = parse_ui_address("Pipeline UI", 8087)
    load_dotenv()
    app = build_interface()
    print("Starting Pipeline UI...")
    launch_ui(app, address.host, address.port)


if __name__ == "__main__":
    main()
