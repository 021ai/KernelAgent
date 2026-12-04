# Copyright (c) Meta Platforms, Inc. and affiliates.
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

"""
Metric Schema Definitions for NCU Profiling and GPU Specifications.

This module provides the single source of truth for:
- NCU profiling metric definitions (keys, labels, units)
- MCU (MUSA) profiling metric definitions (keys, labels, units)
- GPU specification field definitions

Schema Format: List of tuples (display_label, key, unit_suffix)
- display_label: Human-readable name shown in prompts
- key: NCU metric key or GPU spec dictionary key
- unit_suffix: Unit to append after value (e.g., "%", " GB/s", " bytes")

Two profiler families are supported:

``NCU_METRIC_SECTIONS``
    NVIDIA Nsight Compute keys (``sm__*`` / ``dram__*`` / ``l1tex__*`` /
    ``lts__*`` / ``launch__*`` / ``smsp__*``).

``MUSA_METRIC_SECTIONS``
    MUSA MCU keys.  ``triton_kernel_agent.platform.musa.parse_mcu_metrics``
    normalizes MCU's human-readable table into ``mcu::<slug>`` keys, so the
    schema below must use exactly those slugs.  MCU reports the same display
    name in two sections with different units (``Memory Throughput`` appears as
    a percentage in *GPU Speed Of Light Throughput* and as ``Gbyte/s`` in
    *Memory Workload Analysis*); the parser disambiguates the second one by
    appending the unit slug, hence ``mcu::memory_throughput_gbyte_s``.

Use :func:`get_metric_sections` to pick the right table for a platform.
"""

from typing import Dict, List, Tuple

# Type alias for metric definition: (label, key, unit)
MetricDef = Tuple[str, str, str]

# =============================================================================
# GPU Specification Fields
# =============================================================================

GPU_SPEC_FIELDS: List[MetricDef] = [
    ("Name", "name", ""),
    ("Architecture", "architecture", ""),
    ("Peak Memory Bandwidth", "peak_memory_bw_gbps", " GB/s"),
    ("Peak FP32 Performance", "peak_fp32_tflops", " TFLOPS"),
    ("Peak FP16 Performance", "peak_fp16_tflops", " TFLOPS"),
    ("SM Count", "sm_count", ""),
    ("Max Threads per SM", "max_threads_per_sm", ""),
    ("L1 Cache per SM", "l1_cache_kb", " KB"),
    ("L2 Cache (Total)", "l2_cache_mb", " MB"),
]

# Special case: Memory Size has two fields combined
GPU_MEMORY_FIELDS: List[Tuple[str, str, str, str]] = [
    # (label, size_key, type_key, size_unit)
    ("Memory Size", "memory_gb", "memory_type", " GB"),
]

# =============================================================================
# NCU Profiling Metric Sections
# =============================================================================

NCU_METRIC_SECTIONS: Dict[str, List[MetricDef]] = {
    "SM & Compute Utilization": [
        ("SM Cycles Active", "sm__cycles_active.avg", ""),
        ("Warp Active", "sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
        ("Total Instructions Executed", "sm__inst_executed.sum", ""),
        (
            "Tensor Core Utilization",
            "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
            "%",
        ),
        (
            "Tensor Core Pipeline Active",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
            "%",
        ),
    ],
    "Memory Bandwidth & Cache": [
        (
            "DRAM Throughput",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "%",
        ),
        ("DRAM Bandwidth", "dram__bytes.sum.per_second", " bytes/sec"),
        (
            "GPU DRAM Throughput",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "%",
        ),
        ("DRAM Bytes Read", "dram__bytes_read.sum", " bytes"),
        ("DRAM Bytes Write", "dram__bytes_write.sum", " bytes"),
        ("L1 Cache Hit Rate", "l1tex__t_sector_hit_rate.pct", "%"),
        (
            "L1 Throughput",
            "l1tex__throughput.avg.pct_of_peak_sustained_active",
            "%",
        ),
        ("L2 Cache Hit Rate", "lts__t_sector_hit_rate.pct", "%"),
        (
            "L2 Throughput",
            "lts__throughput.avg.pct_of_peak_sustained_active",
            "%",
        ),
    ],
    "Memory Access Patterns": [
        (
            "Memory Coalescing",
            "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
            "%",
        ),
        (
            "Branch Uniformity",
            "smsp__sass_average_branch_targets_threads_uniform.pct",
            "%",
        ),
    ],
    "Occupancy & Resources": [
        ("Occupancy Limited By Blocks", "launch__occupancy_limit_blocks", ""),
        ("Occupancy Limited By Registers", "launch__occupancy_limit_registers", ""),
        (
            "Occupancy Limited By Shared Memory",
            "launch__occupancy_limit_shared_mem",
            "",
        ),
        ("Registers per Thread", "launch__registers_per_thread", ""),
        (
            "Shared Memory per Block",
            "launch__shared_mem_per_block_allocated",
            " bytes",
        ),
    ],
    "Stall Metrics (Warp Issue Stalls)": [
        (
            "Short Scoreboard Stalls",
            "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
            "%",
        ),
        (
            "Long Scoreboard Stalls",
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "%",
        ),
        (
            "Barrier Stalls",
            "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
            "%",
        ),
        (
            "Branch Resolving Stalls",
            "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
            "%",
        ),
    ],
}

# =============================================================================
# MCU (MUSA) Profiling Metric Sections
# =============================================================================
#
# Keys are the ``mcu::<slug>`` names produced by
# ``triton_kernel_agent.platform.musa.parse_mcu_metrics``.  MCU's table has no
# stall/occupancy sections, so the schema is deliberately smaller than the NCU
# one -- but it covers every metric MCU actually emits, which is what makes the
# diagnosis prompt show structured sections instead of one ``### Other Metrics``
# blob.
#
# Units mirror MCU's own ``Metric Unit`` column: ``%``, ``us``, ``cycle``,
# ``Ghz`` and ``Gbyte/s``.

MUSA_METRIC_SECTIONS: Dict[str, List[MetricDef]] = {
    "MP & Compute Utilization": [
        ("Compute (MP) Throughput", "mcu::compute_mp_throughput", "%"),
        (
            "Compute Throughput (roofline alias)",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "%",
        ),
        ("MP Active Cycles", "mcu::mp_active_cycles", " cycles"),
        ("Elapsed Cycles", "mcu::elapsed_cycles", " cycles"),
        ("MP Frequency", "mcu::mp_frequency", " GHz"),
    ],
    "Memory Bandwidth & Cache": [
        ("Memory Throughput", "mcu::memory_throughput", "%"),
        (
            "Memory Throughput (roofline alias)",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
            "%",
        ),
        ("DDR Throughput", "mcu::ddr_throughput", "%"),
        ("L1 Cache Throughput", "mcu::l1_cache_throughput", "%"),
        ("L2 Cache Throughput", "mcu::l2_cache_throughput", "%"),
        ("LLC Throughput", "mcu::llc_throughput", "%"),
        ("Memory Throughput (absolute)", "mcu::memory_throughput_gbyte_s", " GB/s"),
        ("Max Bandwidth", "mcu::max_bandwidth", "%"),
        ("Mem Busy", "mcu::mem_busy", "%"),
        ("Mem Pipes Busy", "mcu::mem_pipes_busy", "%"),
    ],
    "Cache Hit Rates": [
        ("L1 Hit Rate", "mcu::l1_hit_rate", "%"),
        ("L2 Hit Rate", "mcu::l2_hit_rate", "%"),
        ("LLC Hit Rate", "mcu::llc_hit_rate", "%"),
    ],
    "Timing & Clocks": [
        ("Duration", "mcu::duration", " us"),
        ("LLC Frequency", "mcu::llc_frequency", " GHz"),
        ("DDR Frequency", "mcu::ddr_frequency", " GHz"),
    ],
}

#: Platform name -> metric section table.
METRIC_SECTIONS_BY_PLATFORM: Dict[str, Dict[str, List[MetricDef]]] = {
    "cuda": NCU_METRIC_SECTIONS,
    "nvidia": NCU_METRIC_SECTIONS,
    "musa": MUSA_METRIC_SECTIONS,
}


def get_metric_sections(
    platform: str | None = None,
    ncu_metrics: Dict[str, object] | None = None,
) -> Dict[str, List[MetricDef]]:
    """Return the metric section table for ``platform``.

    Args:
        platform: ``"musa"`` / ``"cuda"`` / ``"nvidia"``.  ``None`` or an
            unknown value falls back to the NVIDIA table.
        ncu_metrics: Optional metric dict used as a tie-breaker when
            ``platform`` is unknown.  If any key starts with ``mcu::`` the MUSA
            table is returned, because only MCU emits that prefix.

    Returns:
        The matching section table (never ``None``).
    """
    if platform:
        table = METRIC_SECTIONS_BY_PLATFORM.get(platform.lower())
        if table is not None:
            return table

    if ncu_metrics:
        for key in ncu_metrics:
            if isinstance(key, str) and key.startswith("mcu::"):
                return MUSA_METRIC_SECTIONS

    return NCU_METRIC_SECTIONS
