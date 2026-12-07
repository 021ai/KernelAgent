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

"""NCU wrapper script generation for kernel profiling."""

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from jinja2 import Template

from zjlab_agent.artifacts.runtime_sources import stage_case_runtime


@dataclass(eq=False, repr=False)
class NCUWrapperFactory:
    """Factory for creating NCU wrapper scripts for profiling Triton kernels."""

    # Template file path (relative to this file)
    WRAPPER_TEMPLATE = Path(__file__).parent / "ncu_wrapper_template.j2"

    logger: logging.Logger

    @cached_property
    def template(self) -> Template:
        try:
            source = self.WRAPPER_TEMPLATE.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise FileNotFoundError(f"Template not found: {self.WRAPPER_TEMPLATE}") from None
        return Template(source)

    @staticmethod
    def _module_fields(kernel_file: Path, problem_file: Path) -> dict[str, str]:
        fields = {}
        for role, path in (("kernel", kernel_file), ("problem", problem_file)):
            if not path.exists():
                raise FileNotFoundError(f"{role.capitalize()} file not found: {path}")
            fields[f"{role}_file_parent"] = repr(str(path.parent))
            fields[f"{role}_module"] = path.stem
        return fields

    def create_ncu_wrapper(
        self,
        kernel_file: Path,
        problem_file: Path,
        output_dir: Path,
        dtype_inference: bool = True,
        model_extraction: bool = True,
        target_platform: str = "cuda",
    ) -> Path:
        """
        Create NCU wrapper script for profiling.

        The wrapper handles multiple kernel types:
        - Standard kernels: kernel_function(*inputs)
        - Conv/Linear kernels: Extracts weights from Model
        - RMSNorm kernels: Passes init_inputs (features, eps)

        Args:
            kernel_file: Path to kernel file
            problem_file: Path to problem file
            output_dir: Directory to write wrapper script
            dtype_inference: Enable automatic dtype inference from kernel source (default: True)
            model_extraction: Enable model weight extraction for Conv/Linear kernels (default: True)

        Returns:
            Path to created wrapper script

        Raises:
            FileNotFoundError: If kernel_file or problem_file doesn't exist
            OSError: If output_dir is not writable
        """
        modules = self._module_fields(kernel_file, problem_file)
        output_dir.mkdir(parents=True, exist_ok=True)
        wrapper_file = output_dir / "ncu_wrapper.py"
        uses_musa = target_platform == "musa"
        wrapper_content = self.template.render(
            **modules,
            dtype_inference=dtype_inference and not uses_musa,
            model_extraction=model_extraction,
            target_device="musa" if uses_musa else "cuda",
            warmup_iterations=0 if uses_musa else 3,
        )

        wrapper_file.write_text(wrapper_content)
        stage_case_runtime(output_dir)
        self.logger.info(f"Created NCU wrapper: {wrapper_file}")
        return wrapper_file
