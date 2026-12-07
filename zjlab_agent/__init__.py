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

"""Multi-backend kernel generation and optimization."""

__version__ = "0.1.0"

from .generation.kernel_generation import KernelGenerationAgent
from .verification.candidate_validation import VerificationWorker
from .verification.parallel_verification import WorkerManager
from zjlab_agent.prompts.manager import PromptManager
from zjlab_agent.targets.backends import KernelBackendConfig, KernelBundle, get_kernel_backend

__all__ = [
    "KernelGenerationAgent",
    "VerificationWorker",
    "WorkerManager",
    "PromptManager",
    "KernelBackendConfig",
    "KernelBundle",
    "get_kernel_backend",
]
