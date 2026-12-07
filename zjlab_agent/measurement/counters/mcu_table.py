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

"""Decode human-readable Moore Threads MCU profiling metrics."""

import re
from collections.abc import Iterator

import pandas as pd

from zjlab_agent.diagnostics.signals.metric_schema import COMPUTE_SOL_KEY, MEMORY_SOL_KEY

_NUMBER = r"-?[0-9][0-9,]*(?:\.[0-9]+)?"
_VALUE = re.compile(
    rf"^(?P<value>{_NUMBER})\s*(?P<unit>%|GB/s|MB/s|ns|us|ms|s|cycle|GHz)?$"
)
_METRIC_ALIASES = {
    "compute throughput": COMPUTE_SOL_KEY,
    "compute mp throughput": COMPUTE_SOL_KEY,
    "memory throughput": MEMORY_SOL_KEY,
    "dram throughput": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
}


def _metric_rows(report: str) -> Iterator[tuple[str, float, str]]:
    for line in report.splitlines():
        fields = re.split(r"\s{2,}", line.strip())
        if len(fields) < 2 or not re.match(r"^[A-Za-z]", fields[0]):
            continue
        last = fields[-1]
        if len(fields) >= 3 and re.fullmatch(_NUMBER, last):
            value, unit = last, fields[-2]
        else:
            match = _VALUE.fullmatch(last)
            if match is None:
                continue
            value, unit = match.group("value"), match.group("unit") or ""
        yield fields[0].strip(), float(value.replace(",", "")), unit


def _unique_key(raw_key: str, unit: str, metrics: dict[str, float]) -> str:
    if raw_key not in metrics:
        return raw_key
    suffix = re.sub(r"[^a-z0-9]+", "_", unit.lower()).strip("_") or "duplicate"
    base = f"{raw_key}_{suffix}"
    candidate = base
    occurrence = 1
    while candidate in metrics:
        occurrence += 1
        candidate = f"{base}_{occurrence}"
    return candidate


def parse_mcu_metrics(stdout: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Retain raw metrics and normalize peak percentages for roofline analysis."""
    rows = []
    metrics: dict[str, float] = {}
    for name, value, unit in _metric_rows(stdout):
        rows.append({"Metric Name": name, "Metric Value": value, "Metric Unit": unit})
        slug = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
        raw_key = f"mcu::{slug.replace(' ', '_')}"
        metrics[_unique_key(raw_key, unit, metrics)] = value
        if unit == "%":
            for marker, key in _METRIC_ALIASES.items():
                if marker in slug:
                    metrics.setdefault(key, value)
    return pd.DataFrame(rows), metrics
