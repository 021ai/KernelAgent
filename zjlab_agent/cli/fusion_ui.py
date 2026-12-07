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
"""Gradio UI for FuserAgent (ZJlabAgent project)."""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from pathlib import Path


import gradio as gr
from dotenv import load_dotenv

# Optional imports from our own toolkit
try:
    # direct import when running inside repo
    from zjlab_agent.fusion.stages.extract import extract_subgraphs_to_json  # type: ignore
except Exception:  # pragma: no cover
    extract_subgraphs_to_json = None  # type: ignore

from zjlab_agent.artifacts.files import read_winner_code, zip_from_tar
from zjlab_agent.cli.compile_preview import render_compile_preview
from zjlab_agent.cli.fusion_presenter import (
    format_module_summary,
    format_run_info,
    format_subgraph_artifact,
    format_subgraphs as format_subgraphs,
)
from zjlab_agent.cli.model_selection import (
    ModelCatalog, provider_dropdown_update, provider_key_variable, provider_label,
)
from zjlab_agent.cli.run_credentials import credential_environment
from zjlab_agent.cli.app_launcher import ConsoleValues, console_values, launch_ui, parse_ui_address
from zjlab_agent.cli.problem_catalog import discover_kernelbench, working_directory_roots
from zjlab_agent.fusion.config import OrchestratorConfig
from zjlab_agent.fusion.orchestrator import Orchestrator
from zjlab_agent.fusion.run_workspace import PathSafetyError, prepare_run_workspace, resolve_problem_file
from zjlab_agent.targets.devices import get_platform_choices
from utils.providers import (
    get_available_models,
)


@dataclass
class RunArtifacts:
    status_md: str
    summary_md: str
    code_text: str
    run_info_md: str
    zip_path: Path | None

    def console_values(self) -> ConsoleValues:
        return console_values(self.status_md, self.summary_md, self.code_text, self.run_info_md, self.zip_path)


def run_fuser_problem(
    problem_path: str,
    model_name: str,
    workers: int,
    max_iters: int,
    llm_timeout: int,
    run_timeout: int,
    enable_reasoning: bool,
    user_api_key: str | None = None,
    target_platform: str = "cuda",
    provider_class_name: str = "",
) -> RunArtifacts:
    """Execute the Fuser orchestrator and collect artifacts."""
    if not problem_path:
        return RunArtifacts(
            status_md="❌ Please select a problem file.",
            summary_md="*No summary available.*",
            code_text="",
            run_info_md="",
            zip_path=None,
        )

    try:
        abs_path = resolve_problem_file(problem_path)
    except PathSafetyError as exc:
        return RunArtifacts(
            status_md=f"❌ Invalid problem path: {exc}",
            summary_md="*No summary available.*",
            code_text="",
            run_info_md="",
            zip_path=None,
        )

    key_env_var = ""
    if provider_class_name not in ("RelayProvider", ""):
        key_env_var = provider_key_variable(provider_class_name) or "OPENAI_API_KEY"
    with credential_environment(key_env_var, user_api_key) as effective_key:
        if key_env_var and not effective_key:
            label = provider_label(provider_class_name)
            return RunArtifacts(
                status_md=f"❌ Provide a {label} API key (UI input or {key_env_var} environment variable).",
                summary_md="*No summary available.*",
                code_text="",
                run_info_md="",
                zip_path=None,
            )

        start_time = time.time()
        try:
            cfg = OrchestratorConfig.for_winner(
                problem_path=abs_path,
                model=model_name,
                workers=workers,
                max_iters=max_iters,
                llm_timeout_s=llm_timeout,
                run_timeout_s=run_timeout,
                enable_reasoning_extras=enable_reasoning,
                target_platform=target_platform,
            )

            base_dir = Path.cwd() / ".fuse"
            workspace = prepare_run_workspace(base_dir)

            # Multiprocessing spawn mode for safety inside UI context
            import multiprocessing as mp

            mp.set_start_method("spawn", force=True)
            orch = Orchestrator(
                cfg,
                run_dir=workspace.run_dir,
                workers_dir=workspace.workers,
                orchestrator_dir=workspace.orchestrator,
            )
            summary = orch.run()
            elapsed = time.time() - start_time

            if summary.winner_worker_id is None or not summary.artifact_path:
                status = f"❌ No passing solution. Reason: {summary.reason}"
                run_info = format_run_info(
                    workspace.run_dir, summary.reason, elapsed, summary.winner_worker_id
                )
                return RunArtifacts(
                    status_md=status,
                    summary_md="*No summary available.*",
                    code_text="",
                    run_info_md=run_info,
                    zip_path=None,
                )

            artifact_path = Path(summary.artifact_path)
            code_text = read_winner_code(artifact_path)
            summary_md = format_module_summary(code_text)
            zip_path = zip_from_tar(
                artifact_path, workspace.run_dir / "fused_modules.zip"
            )

            status = (
                "✅ **Success!** "
                f"Worker `{summary.winner_worker_id}` passed via {summary.reason}; elapsed {elapsed:.2f}s"
            )
            run_info = format_run_info(
                workspace.run_dir, summary.reason, elapsed, summary.winner_worker_id
            )
            return RunArtifacts(
                status_md=status,
                summary_md=summary_md,
                code_text=code_text,
                run_info_md=run_info,
                zip_path=zip_path,
            )

        except Exception as exc:
            elapsed = time.time() - start_time
            tb = traceback.format_exc()
            status = "❌ **Error during run**"
            summary_md = f"```\n{tb}\n```"
            run_info = format_run_info(
                workspace.run_dir if "workspace" in locals() else Path("."),
                f"Exception: {exc}",
                elapsed,
                None,
            )
            return RunArtifacts(
                status_md=status,
                summary_md=summary_md,
                code_text="",
                run_info_md=run_info,
                zip_path=None,
            )


class FuserAgentUI:
    """Stateful wrapper for the Gradio UI."""

    def __init__(self) -> None:
        load_dotenv()
        repo_root = Path(__file__).resolve().parents[2]
        repo_problems = repo_root / "external" / "KernelBench" / "KernelBench"
        self.problem_choices = discover_kernelbench(
            (repo_problems, *working_directory_roots(Path.cwd()))
        )

        self.models = ModelCatalog(get_available_models())
        self.model_choices = self.models.models()

    # ---------- Subgraph helpers ----------
    def _compute_fuser_subgraphs(
        self,
        problem_path: Path,
        model: str,
        workers: int,
        max_iters: int,
        llm_timeout: int,
        run_timeout: int,
        target_platform: str = "cuda",
    ) -> str:
        if extract_subgraphs_to_json is None:
            return "*Subgraph extractor not available in this environment.*"
        try:
            _, json_path = extract_subgraphs_to_json(
                problem_path=problem_path,
                model_name=model,
                workers=workers,
                max_iters=max_iters,
                llm_timeout_s=llm_timeout,
                run_timeout_s=run_timeout,
                target_platform=target_platform,
            )
            return format_subgraph_artifact(Path(json_path))
        except Exception as e:
            return f"*Failed to extract subgraphs: {e}*"

    def _compute_torchcompile_subgraphs(
        self, problem_path: Path, strict: bool = False, target_platform: str = "cuda"
    ) -> str:
        return render_compile_preview(problem_path, strict=strict, target_platform=target_platform)

    def run(
        self,
        selected_problem: str,
        custom_problem: str,
        model_name: str,
        workers: int,
        max_iters: int,
        llm_timeout: int,
        run_timeout: int,
        enable_reasoning: bool,
        user_api_key: str | None,
        target_platform: str = "cuda",
        provider_class_name: str = "",
    ) -> tuple[str, str, str, str, str | None]:
        artifacts = run_fuser_problem(
            problem_path=(custom_problem or "").strip() or selected_problem,
            model_name=model_name,
            workers=workers,
            max_iters=max_iters,
            llm_timeout=llm_timeout,
            run_timeout=run_timeout,
            enable_reasoning=enable_reasoning,
            user_api_key=user_api_key,
            target_platform=target_platform,
            provider_class_name=provider_class_name,
        )
        return artifacts.console_values()

    def comparison_views(
        self,
        problem_path: str,
        model: str,
        workers: int,
        max_iters: int,
        llm_timeout: int,
        run_timeout: int,
        platform: str,
        strict_compile: bool,
    ) -> tuple[str, str]:
        try:
            path = Path(problem_path)
            fusion = self._compute_fuser_subgraphs(
                path, model, max(1, workers // 2), max(1, max_iters // 2),
                llm_timeout, run_timeout, target_platform=platform,
            )
            compiled = self._compute_torchcompile_subgraphs(
                path, strict=strict_compile, target_platform=platform,
            )
        except Exception as exc:
            return (
                f"*Subgraph extraction error: {exc}*",
                f"*torch.compile subgraph error: {exc}*",
            )
        return fusion, compiled


    def generate(
        self,
        selected_label: str,
        custom_path: str,
        model: str,
        provider_class_name: str,
        workers: int,
        max_iters: int,
        llm_timeout: int,
        run_timeout: int,
        reasoning: bool,
        platform: str,
        strict_compile: bool,
        api_key: str | None,
    ) -> tuple[str, str, str, str, str, str, str | None]:
        default_path = self.problem_choices[0][1] if self.problem_choices else ""
        selected_path = (custom_path or "").strip() or dict(self.problem_choices).get(
            selected_label, default_path,
        )
        status, summary, code_text, run_info, zip_path = self.run(
            selected_problem=selected_path,
            custom_problem="",
            model_name=model,
            workers=workers,
            max_iters=max_iters,
            llm_timeout=llm_timeout,
            run_timeout=run_timeout,
            enable_reasoning=reasoning,
            user_api_key=api_key,
            target_platform=platform,
            provider_class_name=provider_class_name,
        )
        fuser_md, tc_md = self.comparison_views(
            selected_path, model, workers, max_iters, llm_timeout, run_timeout,
            platform, strict_compile,
        )
        return status, summary, code_text, fuser_md, tc_md, run_info, zip_path


def build_interface() -> gr.Blocks:
    ui = FuserAgentUI()
    default_problem = ui.problem_choices[0][1] if ui.problem_choices else ""

    with gr.Blocks(title="ZJlabAgent FuserAgent") as app:
        gr.Markdown(
            """
# ZJlabAgent — FuserAgent

Select a KernelBench problem, generate fusion-ready PyTorch subgraphs, and download the results.
"""
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Configuration")

                api_key_input = gr.Textbox(
                    label="🔑 API Key (optional)",
                    placeholder="sk-... or anthropic key",
                    type="password",
                    value="",
                    info="Used only for this session; falls back to environment variable. Not needed for Relay provider.",
                )

                problem_dropdown = gr.Dropdown(
                    choices=[label for label, _ in ui.problem_choices],
                    label="📁 KernelBench Problem",
                    value=ui.problem_choices[0][0] if ui.problem_choices else None,
                    interactive=True,
                )

                problem_mapping = {label: path for label, path in ui.problem_choices}

                problem_path_display = gr.Textbox(
                    label="Selected problem path",
                    value=default_problem,
                    interactive=False,
                )

                problem_dropdown.change(
                    fn=lambda label: problem_mapping.get(label, ""),
                    inputs=problem_dropdown,
                    outputs=problem_path_display,
                )

                custom_path_input = gr.Textbox(
                    label="Override problem path (optional)",
                    placeholder="/abs/path/to/problem.py",
                )

                # Model dropdown
                default_model = ui.model_choices[0][1] if ui.model_choices else "gpt-5"
                model_dropdown = gr.Dropdown(
                    choices=[name for name, _ in ui.model_choices],
                    label="Model",
                    value=default_model,
                    info="Model passed to Fuser workers",
                )

                # Provider dropdown
                default_provider_choices = ui.models.providers(default_model)
                provider_dropdown = gr.Dropdown(
                    choices=default_provider_choices,
                    label="Provider",
                    value=default_provider_choices[0][1]
                    if default_provider_choices
                    else None,
                    info="Select which provider to use for this model",
                )

                def select_provider(model: str | None):
                    return gr.update(**provider_dropdown_update(ui.models, model))

                model_dropdown.change(
                    fn=select_provider,
                    inputs=model_dropdown,
                    outputs=provider_dropdown,
                )

                workers_slider = gr.Slider(1, 8, value=4, step=1, label="Workers")
                max_iters_slider = gr.Slider(
                    1, 10, value=5, step=1, label="Max iterations"
                )
                llm_timeout_slider = gr.Slider(
                    60, 3600, value=2400, step=60, label="LLM timeout (s)"
                )
                run_timeout_slider = gr.Slider(
                    60, 3600, value=2400, step=60, label="Run timeout (s)"
                )
                reasoning_checkbox = gr.Checkbox(
                    label="Enable reasoning extras",
                    value=True,
                )
                platform_dropdown = gr.Dropdown(
                    choices=get_platform_choices(),
                    label="Target Platform",
                    value="cuda",
                    info="Select GPU platform (CUDA for NVIDIA, XPU for Intel)",
                )
                strict_compile_checkbox = gr.Checkbox(
                    label="Strict (compile/profiler)",
                    value=False,
                    info="Run torch.compile + profiler to derive subgraphs and kernel counts",
                )

                generate_button = gr.Button("🚀 Run FuserAgent", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("## Results")
                status_output = gr.Markdown(value="*Awaiting run...*")
                with gr.Tabs():
                    with gr.TabItem("Fused Code"):
                        summary_output = gr.Markdown(value="")
                        code_output = gr.Code(language="python", value="", lines=25)
                    with gr.TabItem("FuserAgent Subgraphs"):
                        fuser_subgraphs_output = gr.Markdown(
                            value="*Run first to populate.*"
                        )
                    with gr.TabItem("torch.compile Subgraphs"):
                        tc_subgraphs_output = gr.Markdown(
                            value="*Run first to populate.*"
                        )
                run_info_output = gr.Markdown(value="")
                download_output = gr.File(
                    label="Download fused modules", interactive=False
                )

        generate_button.click(
            fn=ui.generate,
            inputs=[
                problem_dropdown,
                custom_path_input,
                model_dropdown,
                provider_dropdown,
                workers_slider,
                max_iters_slider,
                llm_timeout_slider,
                run_timeout_slider,
                reasoning_checkbox,
                platform_dropdown,
                strict_compile_checkbox,
                api_key_input,
            ],
            outputs=[
                status_output,
                summary_output,
                code_output,
                fuser_subgraphs_output,
                tc_subgraphs_output,
                run_info_output,
                download_output,
            ],
            show_progress=True,
        )

    return app


def main() -> None:
    address = parse_ui_address("FuserAgent UI", 8086)
    app = build_interface()
    print("Starting FuserAgent UI...")
    launch_ui(app, address.host, address.port, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
