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

"""Gradio interface for ZJlabAgent kernel generation."""

import time
from contextlib import suppress
from pathlib import Path
from typing import Any


import gradio as gr
from dotenv import load_dotenv


from zjlab_agent import KernelGenerationAgent
from zjlab_agent.cli.model_selection import (
    ModelCatalog, credential_input_update, provider_dropdown_update, provider_key_variable, provider_label,
)
from zjlab_agent.cli.run_credentials import credential_environment
from zjlab_agent.cli.generation_report import generation_error_fields, generation_fields
from zjlab_agent.cli.app_launcher import launch_ui, parse_ui_address
from zjlab_agent.artifacts.files import read_optional_source
from zjlab_agent.cli.problem_catalog import named_kernelbench_problems
from zjlab_agent.cli.problem_sources import read_problem_descriptor
from zjlab_agent.targets.devices import get_platform_choices, get_platform
from utils.providers import (
    get_available_models,
)


KERNELBENCH_BASE_PATH = (
    Path(__file__).resolve().parents[2] / "external" / "KernelBench" / "KernelBench"
)
KERNELBENCH_LEVEL_LABELS = {
    "level1": "Level 1",
    "level2": "Level 2",
}


def load_kernelbench_problem_map(
    levels: tuple[str, ...] = ("level1", "level2"),
) -> dict[str, Path]:
    return named_kernelbench_problems(KERNELBENCH_BASE_PATH, levels, KERNELBENCH_LEVEL_LABELS)


class TritonKernelUI:
    """Gradio UI wrapper for ZJlabAgent"""

    def __init__(self):
        """Initialize the UI"""
        load_dotenv()
        self.agent = None
        self.last_result = None

        self.models = ModelCatalog(get_available_models())

    def generate_kernel(
        self,
        problem_description: str,
        test_code: str | None = None,
        model_name: str = "o3-2025-04-16",
        provider_class_name: str = "",
        high_reasoning_effort: bool = True,
        user_api_key: str | None = None,
        target_platform: str = "cuda",
    ) -> tuple[str, str, str, str, str, str]:
        """
        Generate a kernel from the problem description

        Args:
            problem_description: Description of the kernel to generate
            test_code: Optional custom test code
            model_name: Model to use
            provider_class_name: Provider class name (e.g., OpenAIProvider)
            high_reasoning_effort: Whether to use high reasoning effort
            user_api_key: Optional API key (not saved, used only for this session)
            target_platform: Target device platform

        Returns:
            - status: Success/failure message
            - kernel_code: Generated kernel code
            - test_code: Generated or provided test code
            - logs: Generation logs and metrics
            - session_info: Session details
            - download_links: Links to generated files
        """
        if not problem_description.strip():
            status = "❌ Please provide a problem description."
            return status, "", "", "", "", ""

        key_env_var = provider_key_variable(provider_class_name)
        provider_cls = self.models.provider(provider_class_name)
        with credential_environment(key_env_var, user_api_key) as effective_key:
            if key_env_var and not effective_key:
                label = provider_label(provider_class_name)
                status = f"❌ Please provide a {label} API key or set {key_env_var} in your environment/.env."
                return status, "", "", "", "", ""

            agent = None
            try:
                # Create agent with selected model and reasoning effort
                start_time = time.time()

                agent = KernelGenerationAgent(
                    model_name=model_name,
                    high_reasoning_effort=high_reasoning_effort,
                    preferred_provider=provider_cls,
                    target_platform=get_platform(target_platform),
                )

                # If provider failed to initialize, return a clear error immediately
                if not getattr(agent, "provider", None):
                    details = getattr(agent, "_provider_error", "Provider unavailable")
                    status = (
                        f"❌ Provider initialization failed for {provider_label(provider_class_name)}: {details}"
                    )
                    return status, "", "", "", "", ""

                # Use provided test code or let agent generate it
                test_input = test_code.strip() if test_code and test_code.strip() else None

                # Generate kernel
                result = agent.generate_kernel(
                    problem_description=problem_description, test_code=test_input
                )

                generation_time = time.time() - start_time

                # Store result for potential download
                self.last_result = result

                return generation_fields(result, generation_time)

            except Exception as e:
                return generation_error_fields(e)
            finally:
                if agent is not None:
                    with suppress(Exception):
                        agent.cleanup()


    def generate_with_status(
        self,
        problem_desc,
        test_code,
        model_name,
        provider_class_name,
        high_reasoning_effort,
        user_api_key,
        platform,
    ):
        """Wrapper for generate_kernel with status updates"""
        try:
            return self.generate_kernel(
                problem_desc,
                test_code,
                model_name,
                provider_class_name,
                high_reasoning_effort,
                user_api_key,
                platform,
            )
        except Exception as e:
            return generation_error_fields(e, label="UI ERROR")


def _create_app() -> gr.Blocks:
    """Create and return the Gradio interface (without launching)"""
    ui = TritonKernelUI()
    # Load KernelBench problems
    kernelbench_problem_map = load_kernelbench_problem_map()

    # Add external problems (manual entries)
    extra_problem_map: dict[str, Path] = {}
    try:
        external_cf = Path(
            "/home/leyuan/workplace/kernel_fuser/external/control_flow.py"
        )
        if external_cf.exists():
            extra_problem_map["External · control_flow"] = external_cf
        else:
            # Fallback to repo-relative external/control_flow.py
            repo_rel_cf = (
                Path(__file__).resolve().parents[2] / "external" / "control_flow.py"
            )
            if repo_rel_cf.exists():
                extra_problem_map["External · control_flow"] = repo_rel_cf
    except Exception:
        # Ignore issues probing external paths
        pass

    # Combine: external first, then KernelBench
    combined_problem_map: dict[str, Path] = {
        **extra_problem_map,
        **kernelbench_problem_map,
    }
    problem_choices = list(combined_problem_map.keys())
    default_problem_choice = problem_choices[0] if problem_choices else None
    default_source = next(iter(combined_problem_map.values()), None)
    default_description = read_optional_source(default_source)

    # Create Gradio interface
    with gr.Blocks(
        title="ZJlabAgent Kernel Generation",
        theme=gr.themes.Soft(),
        css="""
        .container { max-width: 1200px; margin: auto; }
        .code-block { font-family: 'Monaco', 'Consolas', monospace; }
        .success { color: #22c55e; }
        .error { color: #ef4444; }
        """,
    ) as app:
        gr.Markdown(
            """
        # 🚀 ZJlabAgent Kernel Generation

        **AI-Powered GPU Kernel Generation**

        Generate Triton kernels for the selected device. Use the fusion pipeline or Python API for native MUSA bundles.
        """
        )

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("## 📝 Configuration")

                # API Key input (optional, not saved)
                api_key_input = gr.Textbox(
                    label="🔑 LLM API Key (Optional)",
                    placeholder="Paste your API key here, or set it in .env",
                    type="password",
                    interactive=True,
                    info=(
                        "⚠️ Not saved — session-only. Will use the correct env var based on the selected model."
                    ),
                )

                choices = ui.models.models(descriptions=True)
                # Model selection
                model_dropdown = gr.Dropdown(
                    choices=choices,
                    label="🤖 Model Selection",
                    value=choices[0][1],
                    interactive=True,
                )

                # Provider selection (populated based on model)
                default_provider_choices = ui.models.providers(choices[0][1])
                provider_dropdown = gr.Dropdown(
                    choices=default_provider_choices,
                    label="🔌 Provider",
                    value=default_provider_choices[0][1],
                    interactive=True,
                    info="Select which provider to use for this model",
                )

                # High reasoning effort checkbox
                high_reasoning_effort_checkbox = gr.Checkbox(
                    label="🧠 High Reasoning Effort",
                    value=True,
                    info="Use high reasoning effort for better quality (o4-mini and o3 series only)",
                    interactive=True,
                )

                # Platform dropdown
                platform_dropdown = gr.Dropdown(
                    choices=get_platform_choices(),
                    label="🎯 Target Platform",
                    value="cuda",
                    info="CUDA for NVIDIA, MUSA for Moore Threads, and XPU for Intel",
                )

                gr.Markdown("## 🧩 Problem Library")

                problem_dropdown = gr.Dropdown(
                    choices=problem_choices,
                    label="Problem selection",
                    value=default_problem_choice,
                    interactive=bool(problem_choices),
                    info=(
                        "Select a KernelBench problem or an External problem to auto-fill the descriptor below."
                        if problem_choices
                        else (
                            f"No KernelBench problems found at {KERNELBENCH_BASE_PATH} and no external problems detected"
                        )
                    ),
                    allow_custom_value=False,
                )

                # Problem description input
                problem_input = gr.Textbox(
                    label="Override problem descriptor (optional)",
                    placeholder="Select a KernelBench problem above or paste your own problem descriptor...",
                    lines=10,
                    max_lines=20,
                    value=default_description,
                    info="Editing this field overrides the selected descriptor.",
                )

                # Optional test code
                gr.Markdown("### 🧪 Test Code (Optional)")
                gr.Markdown("*Leave empty to auto-generate test code*")
                test_input = gr.Textbox(
                    label="Custom test code",
                    placeholder="# Optional: Provide custom test code\n# If empty, test will be auto-generated",
                    lines=8,
                    max_lines=15,
                )

                # Generate button
                generate_btn = gr.Button(
                    "🚀 Generate Kernel", variant="primary", size="lg"
                )

            with gr.Column(scale=3):
                gr.Markdown("## 📊 Results")

                # Status display
                status_output = gr.Markdown(
                    label="Status", value="*Ready to generate kernels...*"
                )

                # Generated kernel code
                with gr.Tab("🔧 Generated Kernel"):
                    kernel_output = gr.Code(
                        label="Kernel Code",
                        language="python",
                        interactive=False,
                        lines=20,
                    )

                # Generated test code
                with gr.Tab("🧪 Test Code"):
                    test_output = gr.Code(
                        label="Test Code",
                        language="python",
                        interactive=False,
                        lines=15,
                    )

                # Logs and metrics
                with gr.Tab("📈 Generation Logs"):
                    logs_output = gr.Markdown(
                        label="Logs", value="*No generation logs yet...*"
                    )

                # Session information
                with gr.Tab("📁 Session Info"):
                    session_output = gr.Markdown(
                        label="Session Details", value="*No session information yet...*"
                    )

                # Download information
                with gr.Tab("📥 Downloads"):
                    download_output = gr.Markdown(
                        label="Download Information",
                        value="*Generate a kernel to see download options...*",
                    )

        # Event handlers

        def update_problem_descriptor(selection: str | None):
            value = read_problem_descriptor(combined_problem_map, selection)
            return gr.update() if value is None else gr.update(value=value)

        def select_provider(model: str | None):
            return gr.update(**provider_dropdown_update(
                ui.models, model, missing_value="", clear_missing_model=False,
            ))

        def show_credential_requirements(provider: str | None):
            return gr.update(**credential_input_update(provider))

        model_dropdown.change(
            fn=select_provider,
            inputs=model_dropdown,
            outputs=provider_dropdown,
        )

        provider_dropdown.change(
            fn=show_credential_requirements,
            inputs=provider_dropdown,
            outputs=api_key_input,
        )

        if problem_choices:
            problem_dropdown.change(
                fn=update_problem_descriptor,
                inputs=problem_dropdown,
                outputs=problem_input,
            )

            def handle_problem_select(evt: gr.SelectData):
                value = evt.value if getattr(evt, "selected", True) else None
                return update_problem_descriptor(value)

            problem_dropdown.select(
                fn=handle_problem_select,
                inputs=None,
                outputs=problem_input,
            )

        generate_btn.click(
            fn=ui.generate_with_status,
            inputs=[
                problem_input,
                test_input,
                model_dropdown,
                provider_dropdown,
                high_reasoning_effort_checkbox,
                api_key_input,
                platform_dropdown,
            ],
            outputs=[
                status_output,
                kernel_output,
                test_output,
                logs_output,
                session_output,
                download_output,
            ],
            show_progress=True,
        )

        # Footer
        gr.Markdown(
            """
        ---

        **💡 Tips:**
        - Be specific about input/output shapes and data types
        - Include PyTorch equivalent code for reference
        - Check the logs for detailed generation information

        **🔧 Configuration:**
        - Provide your OpenAI or Anthropic API key above (not saved; session-only)
        - Or set the appropriate env var in `.env` (OPENAI_API_KEY or ANTHROPIC_API_KEY)
        - The key is only used for this session and automatically cleared
        """
        )

    return app


def main() -> None:
    address = parse_ui_address("ZJlabAgent Kernel Generation UI", 8085, address_help=True)
    app = _create_app()
    print("Starting ZJlabAgent Kernel Generation UI...")
    print("📝 Provide your OpenAI API key in the UI or configure in .env file")
    launch_ui(app, address.host, address.port)


if __name__ == "__main__":
    main()
