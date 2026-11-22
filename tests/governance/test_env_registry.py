"""Tests for the M0 environment registry (scripts/env_registry.py).

Covers 阶段1_功能模块0 单元测试1/2:
- test_register_and_reload_roundtrip: register → reload roundtrip, idempotent
  upsert, schema validation.
- test_verify_detects_version_mismatch: monkeypatched collector reports
  version drift as ok=False with the exact mismatch field.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.env_registry import (  # noqa: E402
    EnvCheckResult,
    EnvRegistryError,
    FieldMismatch,
    register_environment,
    render_environment_report,
    verify_environment,
)


def _cuda_entry(**overrides):
    entry = {
        "platform": "cuda",
        "host_id": "gpu-node-01",
        "device_name": "NVIDIA A100-SXM4-80GB",
        "driver_version": "535.183.06",
        "toolkit": {"name": "cuda", "version": "12.2"},
        "torch_version": "2.4.0+cu122",
        "triton_version": "3.0.0",
        "profiler_available": True,
        "exclusive_for_timing": True,
        "notes": "",
    }
    entry.update(overrides)
    return entry


def _musa_entry(**overrides):
    entry = {
        "platform": "musa",
        "host_id": "musa-node-01",
        "device_name": "MTT S4000",
        "driver_version": "1.2.0",
        "toolkit": {"name": "torch_musa", "version": "1.3.0"},
        "torch_version": "2.4.0",
        "triton_version": "3.0.0",
        "profiler_available": True,
        "exclusive_for_timing": True,
        "notes": "",
    }
    entry.update(overrides)
    return entry


def _available_collection(platform: str, **overrides):
    payload = {
        "platform": platform,
        "available": True,
        "reason": "",
        "device_name": "NVIDIA A100-SXM4-80GB" if platform == "cuda" else "MTT S4000",
        "driver_version": "535.183.06" if platform == "cuda" else "1.2.0",
        "toolkit": {"name": "cuda", "version": "12.2"}
        if platform == "cuda"
        else {"name": "torch_musa", "version": "1.3.0"},
        "torch_version": "2.4.0+cu122" if platform == "cuda" else "2.4.0",
        "triton_version": "3.0.0",
    }
    payload.update(overrides)
    return payload


class TestRegisterAndReloadRoundtrip:
    """单元测试1: register → reload roundtrip + idempotent upsert."""

    def test_roundtrip_fields_equal(self, tmp_path):
        registry = tmp_path / "registry.json"
        entry_id = register_environment(_cuda_entry(), registry)
        assert entry_id == "cuda@gpu-node-01"

        data = json.loads(registry.read_text(encoding="utf-8"))
        assert data["schema_version"] == 1
        assert len(data["entries"]) == 1
        stored = data["entries"][0]
        for key, value in _cuda_entry().items():
            assert stored[key] == value, f"field {key} changed across roundtrip"
        assert stored["registered_at"], "registered_at must be stamped on first register"

    def test_re_register_same_host_is_idempotent_update(self, tmp_path):
        registry = tmp_path / "registry.json"
        register_environment(_cuda_entry(), registry)
        first = json.loads(registry.read_text(encoding="utf-8"))["entries"][0]
        original_registered_at = first["registered_at"]

        register_environment(_cuda_entry(driver_version="550.54.15"), registry)
        data = json.loads(registry.read_text(encoding="utf-8"))
        assert len(data["entries"]) == 1, "upsert must not duplicate entries"
        updated = data["entries"][0]
        assert updated["driver_version"] == "550.54.15"
        assert updated["registered_at"] == original_registered_at, (
            "registered_at must survive an idempotent update"
        )

    def test_different_hosts_coexist(self, tmp_path):
        registry = tmp_path / "registry.json"
        register_environment(_cuda_entry(), registry)
        register_environment(_cuda_entry(host_id="gpu-node-02"), registry)
        data = json.loads(registry.read_text(encoding="utf-8"))
        assert len(data["entries"]) == 2

    def test_invalid_platform_enum_raises(self, tmp_path):
        with pytest.raises(EnvRegistryError, match="platform"):
            register_environment(_cuda_entry(platform="rocm"), tmp_path / "registry.json")

    def test_empty_required_field_raises(self, tmp_path):
        with pytest.raises(EnvRegistryError, match="device_name"):
            register_environment(_cuda_entry(device_name="  "), tmp_path / "registry.json")

    def test_host_id_with_separator_raises(self, tmp_path):
        with pytest.raises(EnvRegistryError, match="host_id"):
            register_environment(_cuda_entry(host_id="node@1"), tmp_path / "registry.json")

    def test_bad_toolkit_shape_raises(self, tmp_path):
        with pytest.raises(EnvRegistryError, match="toolkit"):
            register_environment(
                _cuda_entry(toolkit="12.2"), tmp_path / "registry.json"
            )

    def test_registry_created_with_parents(self, tmp_path):
        registry = tmp_path / "governance" / "environments" / "registry.json"
        register_environment(_musa_entry(), registry)
        assert registry.exists()


class TestVerifyDetectsVersionMismatch:
    """单元测试2: verify_environment detects version drift."""

    def _register(self, tmp_path, entry=None):
        registry = tmp_path / "registry.json"
        register_environment(entry or _cuda_entry(), registry)
        return registry

    def test_version_mismatch_reports_ok_false(self, tmp_path):
        registry = self._register(tmp_path)
        result = verify_environment(
            "cuda",
            registry,
            collector=lambda: _available_collection("cuda", torch_version="2.5.0"),
        )
        assert isinstance(result, EnvCheckResult)
        assert result.ok is False
        assert len(result.mismatches) == 1
        mismatch = result.mismatches[0]
        assert isinstance(mismatch, FieldMismatch)
        assert mismatch.field == "torch_version"
        assert mismatch.expected == "2.4.0+cu122"
        assert mismatch.actual == "2.5.0"

    def test_all_fields_match_reports_ok_true(self, tmp_path):
        registry = self._register(tmp_path)
        result = verify_environment(
            "cuda", registry, collector=lambda: _available_collection("cuda")
        )
        assert result.ok is True
        assert result.mismatches == []
        checked_fields = {check.field for check in result.checked}
        assert checked_fields == {
            "device_name",
            "driver_version",
            "torch_version",
            "triton_version",
            "toolkit.version",
        }

    def test_toolkit_version_mismatch_detected(self, tmp_path):
        registry = self._register(tmp_path)
        result = verify_environment(
            "cuda",
            registry,
            collector=lambda: _available_collection(
                "cuda", toolkit={"name": "cuda", "version": "12.4"}
            ),
        )
        assert result.ok is False
        assert result.mismatches[0].field == "toolkit.version"

    def test_unavailable_platform_is_mismatch(self, tmp_path):
        registry = self._register(tmp_path, _musa_entry())
        result = verify_environment(
            "musa",
            registry,
            collector=lambda: {
                "platform": "musa",
                "available": False,
                "reason": "torch_musa unavailable: No module named 'torch_musa'",
            },
        )
        assert result.ok is False
        assert result.mismatches[0].field == "platform_availability"
        assert "torch_musa" in result.mismatches[0].actual

    def test_verify_stamps_verified_at(self, tmp_path):
        registry = self._register(tmp_path)
        verify_environment("cuda", registry, collector=lambda: _available_collection("cuda"))
        data = json.loads(registry.read_text(encoding="utf-8"))
        assert data["entries"][0]["verified_at"], "verified_at must be stamped"
        assert data["entries"][0]["last_verify_ok"] is True

    def test_verify_missing_entry_raises(self, tmp_path):
        registry = self._register(tmp_path)
        with pytest.raises(EnvRegistryError, match="no registry entry"):
            verify_environment("musa", registry, collector=lambda: _available_collection("musa"))

    def test_verify_unknown_platform_raises(self, tmp_path):
        registry = self._register(tmp_path)
        with pytest.raises(EnvRegistryError, match="unsupported platform"):
            verify_environment("rocm", registry)

    def test_verify_ambiguous_host_requires_host_id(self, tmp_path):
        registry = tmp_path / "registry.json"
        register_environment(_musa_entry(), registry)
        register_environment(_musa_entry(host_id="musa-node-02"), registry)
        with pytest.raises(EnvRegistryError, match="multiple registry entries"):
            verify_environment("musa", registry, collector=lambda: _available_collection("musa"))
        result = verify_environment(
            "musa",
            registry,
            host_id="musa-node-02",
            collector=lambda: _available_collection("musa"),
        )
        assert result.entry_id == "musa@musa-node-02"

    def test_collector_resolved_from_module_globals(self, tmp_path, monkeypatch):
        """M0-F2: _collect_musa is injectable via monkeypatch (真机复核路径)."""
        import scripts.env_registry as env_registry

        registry = self._register(tmp_path, _musa_entry())
        monkeypatch.setattr(
            env_registry,
            "_collect_musa",
            lambda: _available_collection("musa"),
        )
        result = verify_environment("musa", registry)
        assert result.ok is True


class TestRenderEnvironmentReport:
    def test_report_contains_all_entries(self, tmp_path):
        registry = tmp_path / "registry.json"
        register_environment(_cuda_entry(), registry)
        register_environment(_musa_entry(), registry)
        out_md = tmp_path / "REPORT.md"
        path = render_environment_report(registry, out_md)
        text = path.read_text(encoding="utf-8")
        assert "cuda" in text and "musa" in text
        assert "gpu-node-01" in text and "musa-node-01" in text
        assert "535.183.06" in text
