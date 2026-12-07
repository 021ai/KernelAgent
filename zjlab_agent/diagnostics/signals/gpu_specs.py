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

"""Compatibility entry point for the GPU specification catalog."""

from zjlab_agent.diagnostics.signals.device_catalog import GPU_SPECS_DATABASE, get_gpu_specs, main

__all__ = ["GPU_SPECS_DATABASE", "get_gpu_specs"]


if __name__ == "__main__":
    main()
