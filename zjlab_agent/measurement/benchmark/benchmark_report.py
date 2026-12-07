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

"""Decode a completed kernel benchmark report."""

import statistics
from typing import Any

from zjlab_agent.case_suite import valid_samples


def kernel_measurement(report: dict[str, Any], kernel_name: str) -> dict[str, Any]:
    row = report.get("kernels", {}).get(kernel_name, {})
    raw_samples = row.get("samples_ms", [])
    samples = (
        [float(sample) for sample in raw_samples]
        if isinstance(raw_samples, list) and valid_samples(raw_samples)
        else []
    )
    return {
        "time_ms": statistics.median(samples) if samples else row.get("time_ms", float("inf")),
        "samples_ms": samples,
        "case_measurements": row.get("case_measurements", []),
        "aggregation": row.get("aggregation", "single_case"),
        "speedup": row.get("speedup", 1.0),
    }
