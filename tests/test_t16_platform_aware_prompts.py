"""T16 — platform-aware diagnosis prompt (1-D) and complete MUSA specs (1-F).

Two independent gaps are covered here:

* **1-D** ``kernel_perf_agent/kernel_opt/diagnose_prompt/judger_prompt.py``
  used to hard-code ``"Triton"`` as the kernel kind and ```` ```python ```` as
  the code fence, so a MUSA ``kernel.mu`` bundle was described to the LLM as
  Triton Python.  ``_resolve_kernel_kind`` now derives both from
  ``gpu_specs["platform"]``.
* **1-F** ``triton_kernel_agent/platform/musa.py`` ``get_specs()`` used to
  return only ``name`` / ``multi_processor_count`` / ``total_memory``, which
  ``metric_schema.GPU_SPEC_FIELDS`` does not read — the diagnosis prompt
  therefore showed a single ``- Name:`` line.  ``sm_count`` and ``memory_gb``
  aliases are now emitted alongside the raw properties.

All tests are CPU-only: the MUSA device is faked with ``monkeypatch`` so the
suite runs on machines without ``torch_musa``.
"""

from __future__ import annotations

import sys
import types

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
    _format_gpu_specs,
    _resolve_kernel_kind,
    build_bottleneck_prompt,
)
from kernel_perf_agent.kernel_opt.roofline.ncu_roofline import RooflineResult
from triton_kernel_agent.platform.musa import MusaAcceleratorSpecsProvider

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MUSA_SPECS = {
    "platform": "musa",
    "name": "MTT S5000",
    "sm_count": 60,
    "memory_gb": 79.9,
}

CUDA_SPECS = {
    "platform": "cuda",
    "name": "NVIDIA H100",
    "sm_count": 132,
    "memory_gb": 80.0,
}

MUSA_METRICS = {"mcu::duration": 78.47, "mcu::mem_busy": 2.8}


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


def _build(gpu_specs, **overrides) -> str:
    kwargs = dict(
        kernel_code="__global__ void row_norm(const float* x, float* y) {}",
        ncu_metrics=dict(MUSA_METRICS),
        roofline=_roofline(),
        gpu_specs=gpu_specs,
    )
    kwargs.update(overrides)
    return build_bottleneck_prompt(**kwargs)


# ---------------------------------------------------------------------------
# Group 1 — _resolve_kernel_kind (1-D)
# ---------------------------------------------------------------------------


def test_musa_platform_resolves_to_native_musa_and_cpp_fence():
    assert _resolve_kernel_kind({"platform": "musa"}) == (
        "native MUSA (kernel.mu / mcc)",
        "cpp",
    )


def test_cuda_platform_resolves_to_triton_and_python_fence():
    assert _resolve_kernel_kind({"platform": "cuda"}) == ("Triton", "python")


def test_xpu_platform_resolves_to_triton_and_python_fence():
    assert _resolve_kernel_kind({"platform": "xpu"}) == ("Triton", "python")


@pytest.mark.parametrize("gpu_specs", [None, {}, {"name": "MTT S5000"}])
def test_missing_platform_defaults_to_triton(gpu_specs):
    assert _resolve_kernel_kind(gpu_specs) == ("Triton", "python")


# ---------------------------------------------------------------------------
# Group 2 — build_bottleneck_prompt end-to-end (1-D)
# ---------------------------------------------------------------------------


def test_musa_prompt_describes_native_musa_and_uses_cpp_fence():
    prompt = _build(MUSA_SPECS)
    assert (
        "You are a GPU performance expert analyzing native MUSA (kernel.mu / mcc) "
        "kernel profiling data." in prompt
    )
    assert "```cpp" in prompt
    assert "```python" not in prompt
    assert "analyzing Triton kernel" not in prompt


def test_cuda_prompt_still_describes_triton_and_uses_python_fence():
    prompt = _build(CUDA_SPECS)
    assert "You are a GPU performance expert analyzing Triton kernel profiling data." in prompt
    assert "```python" in prompt
    assert "```cpp" not in prompt
    assert "native MUSA" not in prompt


def test_explicit_kernel_kind_overrides_derivation():
    prompt = _build(MUSA_SPECS, kernel_kind="custom DSL")
    assert "analyzing custom DSL kernel profiling data." in prompt
    # The fence still follows the platform, not the override.
    assert "```cpp" in prompt


def test_prompt_keeps_the_roofline_and_metric_payload():
    prompt = _build(MUSA_SPECS)
    assert "## Roofline Analysis" in prompt
    assert "- Compute SOL: 7.0%" in prompt
    assert "- Memory SOL: 3.5%" in prompt
    assert "- At Roofline: No" in prompt
    assert "## NCU Metrics" in prompt
    # ``mcu::*`` keys are mapped to human labels by ``metric_schema``; the raw
    # key must NOT leak into the prompt.
    assert "### Timing & Clocks" in prompt
    assert "  - Duration: 78.5 us" in prompt
    assert "### Memory Bandwidth & Cache" in prompt
    assert "  - Mem Busy: 2.8%" in prompt
    assert "mcu::duration" not in prompt


# ---------------------------------------------------------------------------
# Group 3 — _format_gpu_specs consumes the 1-F aliases
# ---------------------------------------------------------------------------


def test_format_gpu_specs_renders_sm_count_and_memory_gb():
    text = _format_gpu_specs(
        {"name": "MTT S5000", "sm_count": 60, "memory_gb": 79.9}
    )
    assert "- Name: MTT S5000" in text
    assert "- SM Count: 60" in text
    assert "- Memory Size: 79.9 GB" in text


def test_format_gpu_specs_appends_memory_type_when_present():
    text = _format_gpu_specs(
        {"name": "MTT S5000", "sm_count": 60, "memory_gb": 79.9, "memory_type": "HBM2e"}
    )
    assert "- Memory Size: 79.9 GB HBM2e" in text


def test_format_gpu_specs_returns_na_for_empty_specs():
    assert _format_gpu_specs({}) == "N/A"


def test_format_gpu_specs_skips_absent_fields():
    text = _format_gpu_specs({"name": "MTT S5000"})
    assert text == "- Name: MTT S5000"
    assert "SM Count" not in text
    assert "Memory Size" not in text


def test_musa_prompt_contains_the_hardware_limits():
    """The whole point of 1-F: the prompt must show real limits, not one line."""
    prompt = _build(MUSA_SPECS)
    assert "- Name: MTT S5000" in prompt
    assert "- SM Count: 60" in prompt
    assert "- Memory Size: 79.9 GB" in prompt


# ---------------------------------------------------------------------------
# Group 4 — MusaAcceleratorSpecsProvider.get_specs() aliases (1-F)
# ---------------------------------------------------------------------------


def _install_fake_musa(monkeypatch, props, *, device_name="MTT S5000"):
    """Replace ``torch.musa`` with a stub exposing only the 7 real properties."""
    fake_torch = types.SimpleNamespace(
        musa=types.SimpleNamespace(
            current_device=lambda: 0,
            get_device_name=lambda: device_name,
            get_device_properties=lambda _device: props,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_musa", types.ModuleType("torch_musa"))


def _real_props(**overrides):
    """Mirror the 7 attributes torch_musa 2.7.1 actually exposes."""
    base = dict(
        is_integrated=False,
        is_multi_gpu_board=False,
        major=1,
        minor=0,
        multi_processor_count=60,
        name="MTT S5000",
        total_memory=85813358592,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_get_specs_exposes_sm_count_and_memory_gb_aliases(monkeypatch):
    _install_fake_musa(monkeypatch, _real_props())
    specs = MusaAcceleratorSpecsProvider().get_specs()

    assert specs["platform"] == "musa"
    assert specs["name"] == "MTT S5000"
    # Raw torch_musa properties are preserved.
    assert specs["multi_processor_count"] == 60
    assert specs["total_memory"] == 85813358592
    # 1-F aliases consumed by metric_schema.GPU_SPEC_FIELDS.
    assert specs["sm_count"] == 60
    assert specs["memory_gb"] == 79.9


def test_get_specs_aliases_match_the_raw_properties(monkeypatch):
    _install_fake_musa(monkeypatch, _real_props())
    specs = MusaAcceleratorSpecsProvider().get_specs()
    assert specs["sm_count"] == specs["multi_processor_count"]
    assert specs["memory_gb"] == round(specs["total_memory"] / (1024**3), 1)


def test_get_specs_honours_an_explicit_device_name(monkeypatch):
    _install_fake_musa(monkeypatch, _real_props())
    specs = MusaAcceleratorSpecsProvider().get_specs("Custom MUSA Device")
    assert specs["name"] == "Custom MUSA Device"


def test_get_specs_degrades_when_properties_are_missing(monkeypatch):
    """A torch_musa build without ``total_memory`` must not crash."""
    props = types.SimpleNamespace(multi_processor_count=60)
    _install_fake_musa(monkeypatch, props)
    specs = MusaAcceleratorSpecsProvider().get_specs()
    assert specs["sm_count"] == 60
    assert specs["total_memory"] is None
    assert specs["memory_gb"] is None


def test_get_specs_raises_runtime_error_on_device_query_failure(monkeypatch):
    def _boom(_device):
        raise RuntimeError("no MUSA device")

    fake_torch = types.SimpleNamespace(
        musa=types.SimpleNamespace(
            current_device=lambda: 0,
            get_device_name=lambda: "MTT S5000",
            get_device_properties=_boom,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_musa", types.ModuleType("torch_musa"))

    with pytest.raises(RuntimeError, match="Unable to query MUSA device properties"):
        MusaAcceleratorSpecsProvider().get_specs()


# ---------------------------------------------------------------------------
# Group 5 — 1-D + 1-F integration: real specs feed the real prompt
# ---------------------------------------------------------------------------


def test_real_specs_shape_produces_a_fully_populated_prompt(monkeypatch):
    """End-to-end: ``get_specs()`` output -> ``build_bottleneck_prompt``."""
    _install_fake_musa(monkeypatch, _real_props())
    specs = MusaAcceleratorSpecsProvider().get_specs()

    prompt = _build(specs)
    assert "analyzing native MUSA (kernel.mu / mcc) kernel profiling data." in prompt
    assert "```cpp" in prompt
    assert "- Name: MTT S5000" in prompt
    assert "- SM Count: 60" in prompt
    assert "- Memory Size: 79.9 GB" in prompt


# ---------------------------------------------------------------------------
# Group 6 — optional real-hardware smoke test
# ---------------------------------------------------------------------------


def _musa_available() -> bool:
    try:
        import torch

        return bool(torch.musa.is_available())
    except Exception:  # pragma: no cover - torch_musa absent
        return False


@pytest.mark.skipif(not _musa_available(), reason="MUSA device not available")
def test_get_specs_on_real_hardware_keeps_aliases_consistent():
    specs = MusaAcceleratorSpecsProvider().get_specs()
    assert specs["platform"] == "musa"
    assert specs["sm_count"] == specs["multi_processor_count"]
    assert specs["sm_count"] > 0
    assert specs["memory_gb"] == round(specs["total_memory"] / (1024**3), 1)
    assert specs["memory_gb"] > 0