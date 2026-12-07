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
"""Shared arguments for fusion commands and stage entry points."""

from argparse import ArgumentParser

from zjlab_agent.targets.backends import get_kernel_backend_choices
from zjlab_agent.targets.devices import get_platform_choices


def add_generation_limits(
    parser: ArgumentParser,
    *,
    max_iters: int = 5,
    llm_timeout_s: int = 1200,
    run_timeout_s: int = 1200,
    iteration_help: str | None = None,
) -> None:
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-iters", type=int, default=max_iters, help=iteration_help)
    parser.add_argument("--llm-timeout-s", type=int, default=llm_timeout_s)
    parser.add_argument("--run-timeout-s", type=int, default=run_timeout_s)


def add_target_platform(parser: ArgumentParser, *, help_text: str = "Target platform") -> None:
    parser.add_argument(
        "--target-platform", default="cuda", choices=get_platform_choices(), help=help_text,
    )


def add_source_backend(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--kernel-backend",
        default="triton",
        choices=get_kernel_backend_choices(),
        help="Kernel source backend (default: triton)",
    )
