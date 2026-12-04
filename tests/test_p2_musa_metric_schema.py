"""P2: the diagnosis prompt must show structured metrics on MUSA.

Two independent defects made the ``## NCU Metrics`` section useless on MUSA:

1. **Nested payload.**  Profilers return ``{kernel_name: {metric: value}}``.
   ``_format_ncu_metrics`` iterated the *outer* dict, so the whole per-kernel
   metric dict was rendered as a single Python ``repr`` line under
   ``### Other Metrics``.  The real 2026-11-25 prompt shows exactly that::

       ### Other Metrics
         - kernel: {'mcu::compute_mp_throughput': 6.97, ...}

2. **Zero schema hits.**  ``NCU_METRIC_SECTIONS`` only knows NVIDIA keys
   (``sm__*`` / ``dram__*`` / ``l1tex__*`` / ``lts__*`` / ``launch__*`` /
   ``smsp__*``).  MCU emits ``mcu::*`` keys, so all three structured sections
   rendered empty and every metric fell through to ``### Other Metrics``.

The fix adds ``MUSA_METRIC_SECTIONS`` + ``get_metric_sections()`` in
``metric_schema.py`` and flattens the payload in ``_flatten_ncu_metrics()``.
NVIDIA behaviour must stay byte-identical.
"""
from __future__ import annotations

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
    _flatten_ncu_metrics,
    _format_ncu_metrics,
    build_bottleneck_prompt,
)
from kernel_perf_agent.kernel_opt.diagnose_prompt.metric_schema import (
    METRIC_SECTIONS_BY_PLATFORM,
    MUSA_METRIC_SECTIONS,
    NCU_METRIC_SECTIONS,
    get_metric_sections,
)
from kernel_perf_agent.kernel_opt.roofline.ncu_roofline import RooflineResult


# The exact metric payload from
# ``e2e_results/E1_20261125/E1-6-opt2/work/e1_6_reduction/opt/workers/w0/r2/
# logs/round001_bottleneck_prompt.txt`` (MTT S5000, reduction kernel).
REAL_MUSA_METRICS = {
    "kernel": {
        "mcu::compute_mp_throughput": 6.97,
        "sm__throughput.avg.pct_of_peak_sustained_elapsed": 6.97,
        "mcu::memory_throughput": 3.49,
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": 3.49,
        "mcu::l1_cache_throughput": 3.26,
        "mcu::l2_cache_throughput": 0.07,
        "mcu::llc_throughput": 2.8,
        "mcu::ddr_throughput": 3.49,
        "mcu::duration": 78.47,
        "mcu::elapsed_cycles": 137323.0,
        "mcu::mp_active_cycles": 129209.0,
        "mcu::mp_frequency": 1.75,
        "mcu::llc_frequency": 1.6,
        "mcu::ddr_frequency": 1.2,
        "mcu::memory_throughput_gbyte_s": 53.67,
        "mcu::mem_busy": 2.8,
        "mcu::max_bandwidth": 3.49,
        "mcu::mem_pipes_busy": 0.0,
        "mcu::l1_hit_rate": 100.0,
        "mcu::l2_hit_rate": 0.0,
        "mcu::llc_hit_rate": 0.0,
    }
}

NVIDIA_METRICS = {
    "sm__cycles_active.avg": 12345.0,
    "sm__warps_active.avg.pct_of_peak_sustained_active": 45.2,
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": 78.9,
    "l1tex__t_sector_hit_rate.pct": 92.1,
    "lts__t_sector_hit_rate.pct": 66.4,
    "launch__registers_per_thread": 40,
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct": 3.2,
}


def _roofline() -> RooflineResult:
    return RooflineResult(
        bottleneck="underutilized",
        compute_sol_pct=7.0,
        memory_sol_pct=3.5,
        efficiency_pct=7.0,
        headroom_pct=93.0,
        at_roofline=False,
        uses_tensor_cores=False,
        warnings=[],
    )


# =============================================================================
# metric_schema: MUSA table
# =============================================================================


def test_musa_schema_covers_every_metric_mcu_emits():
    """Every ``mcu::*`` key in the real payload must be in the schema.

    Otherwise it silently falls through to ``### Other Metrics`` and the LLM
    sees a raw slug instead of a labelled value.
    """
    schema_keys = {key for _, key, _ in sum(MUSA_METRIC_SECTIONS.values(), [])}
    emitted = {k for k in REAL_MUSA_METRICS["kernel"] if k.startswith("mcu::")}

    missing = emitted - schema_keys
    assert not missing, f"mcu:: keys missing from MUSA_METRIC_SECTIONS: {missing}"


def test_musa_schema_has_no_dead_entries():
    """Every schema key must be a key MCU actually emits."""
    schema_keys = {key for _, key, _ in sum(MUSA_METRIC_SECTIONS.values(), [])}
    emitted = set(REAL_MUSA_METRICS["kernel"])

    dead = schema_keys - emitted
    assert not dead, f"MUSA_METRIC_SECTIONS keys never emitted by MCU: {dead}"


def test_musa_schema_units_match_mcu_units():
    """Units must mirror MCU's own ``Metric Unit`` column."""
    units = {key: unit for _, key, unit in sum(MUSA_METRIC_SECTIONS.values(), [])}

    assert units["mcu::compute_mp_throughput"] == "%"
    assert units["mcu::duration"] == " us"
    assert units["mcu::elapsed_cycles"] == " cycles"
    assert units["mcu::mp_frequency"] == " GHz"
    assert units["mcu::memory_throughput_gbyte_s"] == " GB/s"


def test_musa_and_ncu_tables_are_disjoint():
    """A key must not appear in both tables, or dispatch becomes ambiguous."""
    musa_keys = {key for _, key, _ in sum(MUSA_METRIC_SECTIONS.values(), [])}
    ncu_keys = {key for _, key, _ in sum(NCU_METRIC_SECTIONS.values(), [])}

    assert not (musa_keys & ncu_keys)


# =============================================================================
# get_metric_sections dispatch
# =============================================================================


@pytest.mark.parametrize("platform", ["musa", "MUSA", "Musa"])
def test_get_metric_sections_selects_musa_case_insensitively(platform):
    assert get_metric_sections(platform) is MUSA_METRIC_SECTIONS


@pytest.mark.parametrize("platform", ["cuda", "nvidia", "CUDA"])
def test_get_metric_sections_selects_nvidia(platform):
    assert get_metric_sections(platform) is NCU_METRIC_SECTIONS


@pytest.mark.parametrize("platform", [None, "", "unknown-platform"])
def test_get_metric_sections_defaults_to_nvidia(platform):
    assert get_metric_sections(platform) is NCU_METRIC_SECTIONS


def test_get_metric_sections_infers_musa_from_metric_keys():
    """With no platform hint, ``mcu::`` keys must still select the MUSA table."""
    flat = REAL_MUSA_METRICS["kernel"]
    assert get_metric_sections(None, flat) is MUSA_METRIC_SECTIONS


def test_get_metric_sections_infers_nvidia_from_metric_keys():
    assert get_metric_sections(None, NVIDIA_METRICS) is NCU_METRIC_SECTIONS


def test_platform_table_registry_is_consistent():
    assert METRIC_SECTIONS_BY_PLATFORM["musa"] is MUSA_METRIC_SECTIONS
    assert METRIC_SECTIONS_BY_PLATFORM["cuda"] is NCU_METRIC_SECTIONS
    assert METRIC_SECTIONS_BY_PLATFORM["nvidia"] is NCU_METRIC_SECTIONS


# =============================================================================
# _flatten_ncu_metrics
# =============================================================================


def test_flatten_unwraps_single_kernel():
    assert _flatten_ncu_metrics(REAL_MUSA_METRICS) == REAL_MUSA_METRICS["kernel"]


def test_flatten_passes_flat_dict_through():
    assert _flatten_ncu_metrics(NVIDIA_METRICS) == NVIDIA_METRICS


def test_flatten_handles_empty_dict():
    assert _flatten_ncu_metrics({}) == {}


def test_flatten_skips_pytorch_internal_kernels():
    """``at::*`` kernels are PyTorch internals, not the kernel under test."""
    payload = {
        "at::native::vectorized_elementwise_kernel": {"dram__bytes.sum": 1.0},
        "void at::native::reduce_kernel": {"dram__bytes.sum": 2.0},
        "my_triton_kernel": {"dram__bytes.sum": 3.0},
    }
    assert _flatten_ncu_metrics(payload) == {"dram__bytes.sum": 3.0}


def test_flatten_falls_back_to_pytorch_kernel_when_only_option():
    payload = {"at::native::reduce_kernel": {"dram__bytes.sum": 2.0}}
    assert _flatten_ncu_metrics(payload) == {"dram__bytes.sum": 2.0}


# =============================================================================
# _format_ncu_metrics: MUSA
# =============================================================================


def test_musa_metrics_render_structured_sections():
    """The regression: the whole dict used to render as one ``repr`` line."""
    out = _format_ncu_metrics(REAL_MUSA_METRICS, platform="musa")

    assert "### MP & Compute Utilization" in out
    assert "### Memory Bandwidth & Cache" in out
    assert "### Cache Hit Rates" in out
    assert "### Timing & Clocks" in out

    # Labelled values, not raw slugs.
    assert "Compute (MP) Throughput: 6.97%" in out
    assert "Memory Throughput (absolute): 53.7 GB/s" in out
    assert "L1 Hit Rate: 100%" in out
    assert "Duration: 78.5 us" in out


def test_musa_metrics_do_not_leak_python_repr():
    """No ``{'mcu::...': ...}`` blob may survive into the prompt."""
    out = _format_ncu_metrics(REAL_MUSA_METRICS, platform="musa")

    assert "{'mcu::" not in out
    assert "- kernel:" not in out


def test_musa_metrics_leave_no_other_metrics_section():
    """Every emitted metric is covered, so the catch-all must be absent."""
    out = _format_ncu_metrics(REAL_MUSA_METRICS, platform="musa")

    assert "### Other Metrics" not in out


def test_musa_metrics_platform_inferred_without_hint():
    """``build_bottleneck_prompt`` may pass ``platform=None``; inference must work."""
    assert _format_ncu_metrics(REAL_MUSA_METRICS) == _format_ncu_metrics(
        REAL_MUSA_METRICS, platform="musa"
    )


def test_musa_cycle_counters_render_as_integers():
    """``129209.0`` must not become ``1.29e+05``."""
    out = _format_ncu_metrics(REAL_MUSA_METRICS, platform="musa")

    assert "MP Active Cycles: 129209 cycles" in out
    assert "Elapsed Cycles: 137323 cycles" in out
    assert "e+05" not in out


def test_musa_metrics_accept_flat_payload():
    out = _format_ncu_metrics(REAL_MUSA_METRICS["kernel"], platform="musa")

    assert "Compute (MP) Throughput: 6.97%" in out
    assert "### Other Metrics" not in out


def test_musa_metrics_empty_payload_renders_na():
    assert _format_ncu_metrics({}, platform="musa") == "N/A"


# =============================================================================
# _format_ncu_metrics: NVIDIA must be unchanged
# =============================================================================


def test_nvidia_metrics_render_structured_sections():
    out = _format_ncu_metrics(NVIDIA_METRICS, platform="cuda")

    assert "### SM & Compute Utilization" in out
    assert "### Memory Bandwidth & Cache" in out
    assert "### Occupancy & Resources" in out
    assert "### Stall Metrics (Warp Issue Stalls)" in out

    assert "SM Cycles Active: 12345" in out
    assert "Warp Active: 45.2%" in out
    assert "DRAM Throughput: 78.9%" in out
    assert "Registers per Thread: 40" in out
    assert "Barrier Stalls: 3.2%" in out


def test_nvidia_metrics_keep_other_metrics_catch_all():
    payload = dict(NVIDIA_METRICS, some_unknown_metric=1.5)
    out = _format_ncu_metrics(payload, platform="cuda")

    assert "### Other Metrics" in out
    assert "some_unknown_metric: 1.5" in out


def test_nvidia_metrics_do_not_use_musa_sections():
    out = _format_ncu_metrics(NVIDIA_METRICS, platform="cuda")

    assert "### MP & Compute Utilization" not in out
    assert "### Cache Hit Rates" not in out


def test_nvidia_nested_payload_is_flattened():
    out = _format_ncu_metrics({"my_triton_kernel": NVIDIA_METRICS}, platform="cuda")

    assert "DRAM Throughput: 78.9%" in out
    assert "- my_triton_kernel:" not in out


# =============================================================================
# build_bottleneck_prompt end-to-end
# =============================================================================


def test_build_prompt_musa_uses_musa_sections_and_cpp_fence():
    prompt = build_bottleneck_prompt(
        kernel_code="__global__ void k() {}",
        ncu_metrics=REAL_MUSA_METRICS,
        roofline=_roofline(),
        gpu_specs={"name": "MTT S5000", "platform": "musa"},
    )

    assert "### MP & Compute Utilization" in prompt
    assert "Compute (MP) Throughput: 6.97%" in prompt
    assert "```cpp" in prompt
    assert "native MUSA (kernel.mu / mcc)" in prompt
    assert "{'mcu::" not in prompt


def test_build_prompt_nvidia_uses_ncu_sections_and_python_fence():
    prompt = build_bottleneck_prompt(
        kernel_code="import triton",
        ncu_metrics={"my_kernel": NVIDIA_METRICS},
        roofline=_roofline(),
        gpu_specs={"name": "NVIDIA H100 NVL 94GB"},
    )

    assert "### SM & Compute Utilization" in prompt
    assert "DRAM Throughput: 78.9%" in prompt
    assert "```python" in prompt
    assert "analyzing Triton kernel profiling data" in prompt


def test_build_prompt_has_no_unrendered_placeholders():
    prompt = build_bottleneck_prompt(
        kernel_code="__global__ void k() {}",
        ncu_metrics=REAL_MUSA_METRICS,
        roofline=_roofline(),
        gpu_specs={"name": "MTT S5000", "platform": "musa"},
    )

    for placeholder in ("{ncu_metrics}", "{gpu_specs}", "{kernel_code}", "{code_fence}"):
        assert placeholder not in prompt