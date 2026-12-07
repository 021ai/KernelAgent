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

"""Read Nsight Compute metric tables and serialize prompt values."""

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from zjlab_agent.diagnostics.signals.metric_schema import COMPUTE_SOL_KEY, MEMORY_SOL_KEY


# This selection of metrics is inspried by the CudaForge team (https://github.com/OptimAI-Lab/CudaForge/tree/main)

METRICS = ",".join(
    [
        "sm__cycles_active.avg",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "launch__occupancy_limit_blocks",
        "launch__occupancy_limit_registers",
        "launch__occupancy_limit_shared_mem",
        "launch__registers_per_thread",
        "sm__inst_executed.sum",
        "sm__inst_executed_pipe_fp32.avg.pct_of_peak_sustained_active",
        "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__bytes.sum.per_second",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "launch__shared_mem_per_block_allocated",
        "l1tex__t_sector_hit_rate.pct",
        "l1tex__throughput.avg.pct_of_peak_sustained_active",
        "lts__t_sector_hit_rate.pct",
        "lts__throughput.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
        "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
        "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct",
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
        "smsp__sass_average_branch_targets_threads_uniform.pct",
        # new metrics for SOL
        COMPUTE_SOL_KEY,
        MEMORY_SOL_KEY,
    ]
)

# List version for convenient header selection
METRIC_COLUMNS: list[str] = [s.strip() for s in METRICS.split(",")]


class MetricSelectionPolicy(Enum):
    """Policy for selecting rows when multiple rows exist for a kernel."""

    FIRST = "first"
    LAST = "last"
    MAX_CYCLES = "max_cycles"


def _apply_selection_policy(df: pd.DataFrame, policy: MetricSelectionPolicy) -> pd.DataFrame:
    if len(df) <= 1:
        return df
    if policy == MetricSelectionPolicy.FIRST:
        return df.iloc[:1]
    if policy == MetricSelectionPolicy.MAX_CYCLES and "sm__cycles_active.avg" in df:
        return df.sort_values("sm__cycles_active.avg", ascending=False).head(1)
    return df.iloc[-1:]


def _filter_by_kernel_names(
    df: pd.DataFrame,
    name_list: Sequence[str],
    policy: MetricSelectionPolicy,
    keep_cols: list[str],
) -> pd.DataFrame:
    if len(name_list) == 0:
        return pd.DataFrame(columns=keep_cols)
    kernel_names = df["Kernel Name"].astype(str)
    selections = []
    for name in name_list:
        matched = df.loc[kernel_names.str.contains(name, regex=False, na=False)]
        if not matched.empty:
            selections.append(_apply_selection_policy(matched, policy))
    if selections:
        return pd.concat(selections, ignore_index=True)
    return pd.DataFrame(columns=keep_cols)


def _ncu_header_line(path: Path) -> int:
    skipped = 0
    with path.open() as report:
        for line in report:
            if line.lstrip().startswith(('"ID",', "ID,")):
                break
            skipped += 1
    return skipped


def load_ncu_metrics(
    csv_path: str | Path,
    columns: Sequence[str] | None = None,
    extra_keep: Sequence[str] | None = ("Kernel Name",),
    coerce_numeric: bool = True,
    name_list: Sequence[str] | None = None,
    select: MetricSelectionPolicy = MetricSelectionPolicy.LAST,
) -> pd.DataFrame:
    """Read requested NCU metrics and select one row per matching kernel."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    frame = pd.read_csv(path, skiprows=_ncu_header_line(path), low_memory=False)
    metric_cols = [name for name in (columns if columns is not None else METRIC_COLUMNS) if name in frame]
    keep_cols = [name for name in (extra_keep or ()) if name in frame] + metric_cols
    if not keep_cols:
        raise ValueError("No requested columns found in the CSV header.")

    selected = frame[keep_cols].copy()
    if not selected.empty:
        first_row = selected.iloc[0].astype(str).str.lower()
        if first_row.str.contains(r"%|inst|cycle|block|register", na=False).any():
            selected = selected.iloc[1:].reset_index(drop=True)
    if coerce_numeric:
        selected[metric_cols] = (
            selected[metric_cols].replace({",": "", "%": ""}, regex=True)
            .apply(pd.to_numeric, errors="coerce")
        )
    if name_list:
        return _filter_by_kernel_names(selected, name_list, select, keep_cols)
    return _apply_selection_policy(selected, select)


def _json_value(value: Any, round_digits: int | None) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, pd.Timedelta, pd.Interval)):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if round_digits is not None:
            return round(value, round_digits)
    return value


def metrics_to_prompt(
    df: pd.DataFrame,
    title: str = "GPU Profiling Metrics:",
    key_by: str = "Kernel Name",
    round_digits: int | None = 3,
    compact: bool = False,
    keep_cols: list[str] | None = None,
) -> str:
    """Serialize metrics, keeping legacy keyed and unkeyed JSON shapes."""
    if df is None or df.empty:
        return "{}"

    columns = list(df.columns)
    if round_digits is not None:
        numeric_cols = df.select_dtypes(include="number").columns
        if len(numeric_cols):
            df = df.copy()
            df[numeric_cols] = df[numeric_cols].round(round_digits)

    keyed = key_by in columns
    if keyed and keep_cols is not None:
        columns = [key_by] + [name for name in columns if name != key_by and name in keep_cols]
    elif keyed:
        columns = [key_by] + [name for name in columns if name != key_by]
    records = df[columns].to_dict(orient="records") if keyed else df.to_dict(orient="records")
    if keyed:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            key = str(record.pop(key_by))
            values = {name: _json_value(value, round_digits) for name, value in record.items()}
            grouped.setdefault(key, []).append(values)
        payload = {key: rows if len(rows) > 1 else rows[0] for key, rows in grouped.items()}
    else:
        payload = [
            {name: _json_value(value, round_digits) for name, value in record.items()}
            for record in records
        ]
    return json.dumps(payload, ensure_ascii=False, indent=None if compact else 2)
