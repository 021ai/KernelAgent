"""Environment registry for the three platform smoke/governance stack (M0).

Registers real-machine environment entries (driver / toolkit / torch /
triton versions) into ``governance/environments/registry.json`` and
verifies that the *current* machine still matches its registered entry,
so the paper's environment section always equals what actually ran.

Run with ``python -m scripts.env_registry --help`` from the repo root.

Design notes (阶段1_功能模块0 §3.1):
- ``register_environment`` upserts by ``(platform, host_id)`` and writes
  atomically (``.tmp`` + ``os.replace``) so concurrent CI runs cannot
  corrupt the file.
- ``verify_environment`` dispatches to a per-platform collector
  (``_collect_cuda`` / ``_collect_musa`` / ``_collect_xpu``) resolved at
  call time from module globals, which keeps the collectors injectable
  (tests monkeypatch ``scripts.env_registry._collect_musa``).
- Comparison is strict string equality: version drift must be an
  explicit registry update, never a silent pass.
- Collectors degrade gracefully: on a machine without the platform
  runtime they return ``{"available": False, "reason": ...}`` instead of
  raising, and ``verify_environment`` reports an explicit
  ``platform_availability`` mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
PLATFORMS = ("cuda", "musa", "xpu")

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "governance" / "environments" / "registry.json"
)

# Fields compared by verify_environment (toolkit version compared separately
# as "toolkit.version"). All comparisons are exact string equality.
_COMPARE_FIELDS = ("device_name", "driver_version", "torch_version", "triton_version")

# Identity fields that must be non-empty strings in a registered entry.
_REQUIRED_NON_EMPTY = ("platform", "host_id", "device_name", "driver_version", "torch_version")


class EnvRegistryError(ValueError):
    """Raised for schema violations or registry lookup failures."""


@dataclass
class FieldCheck:
    """One field comparison performed by ``verify_environment``."""

    field: str
    expected: str
    actual: str
    ok: bool


@dataclass
class FieldMismatch:
    """A failed field comparison."""

    field: str
    expected: str
    actual: str


@dataclass
class EnvCheckResult:
    """Outcome of ``verify_environment``.

    ``ok=False`` must fail the CI smoke job: the paper environment table
    is only valid if it matches the machine that produced the numbers.
    """

    platform: str
    entry_id: str
    checked: list[FieldCheck] = field(default_factory=list)
    mismatches: list[FieldMismatch] = field(default_factory=list)
    ok: bool = False
    collected_at: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "entry_id": self.entry_id,
            "ok": self.ok,
            "collected_at": self.collected_at,
            "reason": self.reason,
            "checked": [vars(check) for check in self.checked],
            "mismatches": [vars(mismatch) for mismatch in self.mismatches],
        }


# ---------------------------------------------------------------------------
# Registry I/O
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_registry(registry_path: Path) -> dict[str, Any]:
    """Load the registry, raising ``EnvRegistryError`` when malformed."""
    registry_path = Path(registry_path)
    if not registry_path.exists():
        raise EnvRegistryError(f"registry not found: {registry_path}")
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EnvRegistryError(f"registry is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise EnvRegistryError("registry must be an object with an 'entries' list")
    return data


def _validate_entry(entry: dict[str, Any]) -> None:
    """Validate one registry entry against the M0 schema."""
    if not isinstance(entry, dict):
        raise EnvRegistryError("entry must be a JSON object")
    for name in _REQUIRED_NON_EMPTY:
        value = entry.get(name)
        if not isinstance(value, str) or not value.strip():
            raise EnvRegistryError(f"entry field {name!r} must be a non-empty string")
    if entry["platform"] not in PLATFORMS:
        raise EnvRegistryError(
            f"platform must be one of {PLATFORMS}, got {entry['platform']!r}"
        )
    if "@" in entry["host_id"]:
        raise EnvRegistryError("host_id must not contain '@' (entry-id separator)")
    toolkit = entry.get("toolkit")
    if not isinstance(toolkit, dict):
        raise EnvRegistryError("entry field 'toolkit' must be an object")
    for name in ("name", "version"):
        value = toolkit.get(name)
        if not isinstance(value, str) or not value.strip():
            raise EnvRegistryError(f"toolkit.{name} must be a non-empty string")
    triton_version = entry.get("triton_version")
    if not isinstance(triton_version, str):
        raise EnvRegistryError("entry field 'triton_version' must be a string")
    for name in ("profiler_available", "exclusive_for_timing"):
        if name in entry and not isinstance(entry[name], bool):
            raise EnvRegistryError(f"entry field {name!r} must be a boolean")
    registered_at = entry.get("registered_at")
    if registered_at is not None:
        if not isinstance(registered_at, str) or not registered_at.strip():
            raise EnvRegistryError("registered_at must be a non-empty string or null")
        try:
            datetime.fromisoformat(registered_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise EnvRegistryError(f"registered_at is not ISO-8601: {exc}") from exc


def register_environment(entry: dict[str, Any], registry_path: Path) -> str:
    """Upsert one environment entry and return its stable id.

    Re-registering the same ``(platform, host_id)`` is an idempotent
    update: ``registered_at`` keeps its original value, every other
    field is refreshed.
    """
    _validate_entry(entry)
    registry_path = Path(registry_path)
    try:
        data = load_registry(registry_path)
    except EnvRegistryError as exc:
        if "registry not found" not in str(exc):
            raise
        data = {"schema_version": SCHEMA_VERSION, "entries": []}
    if data.get("schema_version") != SCHEMA_VERSION:
        raise EnvRegistryError(
            f"unsupported registry schema_version {data.get('schema_version')!r}"
        )

    record = dict(entry)
    record.setdefault("profiler_available", True)
    record.setdefault("exclusive_for_timing", True)
    record.setdefault("notes", "")
    record["verified_at"] = record.get("verified_at")

    entry_id = f"{entry['platform']}@{entry['host_id']}"
    existing = [
        item
        for item in data["entries"]
        if item.get("platform") == entry["platform"]
        and item.get("host_id") == entry["host_id"]
    ]
    if existing:
        previous = existing[0]
        record.setdefault("registered_at", previous.get("registered_at"))
        data["entries"].remove(previous)
    else:
        record.setdefault("registered_at", _now_iso())
    record.setdefault("verified_at", None)
    data["entries"].append(record)
    _atomic_write_json(registry_path, data)
    return entry_id


# ---------------------------------------------------------------------------
# Per-platform collectors
# ---------------------------------------------------------------------------


def _base_collection(platform: str) -> dict[str, Any]:
    return {
        "platform": platform,
        "available": False,
        "reason": "",
        "device_name": "",
        "driver_version": "",
        "toolkit": {"name": "", "version": ""},
        "torch_version": "",
        "triton_version": "",
    }


def _triton_version() -> str:
    try:
        import triton  # noqa: PLC0415 (runtime probe)
    except ImportError:
        return ""
    return getattr(triton, "__version__", "")


def _run_tool(cmd: list[str], timeout_s: float = 15.0) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout or ""


def _first_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


_DRIVER_VERSION_RE = re.compile(r"(?im)driver\s*version\s*[:=]?\s*([0-9][^\s,;]*)")


def _driver_version_from_text(text: str) -> str:
    match = _DRIVER_VERSION_RE.search(text)
    return match.group(1) if match else ""


def _collect_cuda() -> dict[str, Any]:
    """Collect the live CUDA environment (nvidia-smi / torch.cuda)."""
    info = _base_collection("cuda")
    try:
        import torch  # noqa: PLC0415 (runtime probe)
    except ImportError as exc:
        info["reason"] = f"torch unavailable: {exc}"
        return info
    info["torch_version"] = torch.__version__
    info["triton_version"] = _triton_version()
    try:
        if not torch.cuda.is_available():
            info["reason"] = "torch.cuda.is_available() is False"
            return info
        info["device_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception as exc:  # pragma: no cover - driver-level failures
        info["reason"] = f"torch.cuda probe failed: {exc}"
        return info
    info["driver_version"] = _first_line(
        _run_tool(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    ) or _driver_version_from_text(_run_tool(["nvidia-smi"]))
    info["toolkit"] = {"name": "cuda", "version": str(torch.version.cuda or "")}
    info["available"] = True
    return info


def _collect_musa() -> dict[str, Any]:
    """Collect the live MUSA environment (torch_musa / mthreads-gmi).

    M0-F2: the MUSA collector reports ``torch.musa`` device/toolkit info
    plus the driver version from ``mthreads-gmi``. On machines without
    ``torch_musa`` it returns ``available=False`` with the reason, which
    ``verify_environment`` turns into an explicit mismatch.
    """
    info = _base_collection("musa")
    try:
        import torch  # noqa: PLC0415 (runtime probe)
    except ImportError as exc:
        info["reason"] = f"torch unavailable: {exc}"
        return info
    info["torch_version"] = torch.__version__
    info["triton_version"] = _triton_version()
    try:
        import torch_musa  # noqa: PLC0415 (runtime probe)
    except ImportError as exc:
        info["reason"] = f"torch_musa unavailable: {exc}"
        return info
    info["toolkit"] = {
        "name": "torch_musa",
        "version": str(getattr(torch_musa, "__version__", "") or ""),
    }
    try:
        if not torch.musa.is_available():
            info["reason"] = "torch.musa.is_available() is False"
            return info
        info["device_name"] = torch.musa.get_device_name(torch.musa.current_device())
    except Exception as exc:  # pragma: no cover - driver-level failures
        info["reason"] = f"torch.musa probe failed: {exc}"
        return info
    info["driver_version"] = _first_line(
        _run_tool(["mthreads-gmi", "--query-gpu=driver_version", "--format=csv,noheader"])
    ) or _driver_version_from_text(_run_tool(["mthreads-gmi"]))
    info["available"] = True
    return info


def _collect_xpu() -> dict[str, Any]:
    """Collect the live Intel XPU environment (torch.xpu / xpu-smi).

    Pre-M1.4 the XPU platform stack is not registered; the collector
    still reports availability so the smoke matrix can mark the xpu lane
    ``skipped`` instead of crashing.
    """
    info = _base_collection("xpu")
    try:
        import torch  # noqa: PLC0415 (runtime probe)
    except ImportError as exc:
        info["reason"] = f"torch unavailable: {exc}"
        return info
    info["torch_version"] = torch.__version__
    info["triton_version"] = _triton_version()
    try:
        if not getattr(torch, "xpu", None) or not torch.xpu.is_available():
            info["reason"] = "torch.xpu.is_available() is False"
            return info
        info["device_name"] = torch.xpu.get_device_name(torch.xpu.current_device())
    except Exception as exc:  # pragma: no cover - driver-level failures
        info["reason"] = f"torch.xpu probe failed: {exc}"
        return info
    info["driver_version"] = _driver_version_from_text(_run_tool(["xpu-smi", "discovery"]))
    info["toolkit"] = {"name": "xpu", "version": str(getattr(torch.version, "xpu", "") or "")}
    info["available"] = True
    return info


def _resolve_collector(platform: str) -> Callable[[], dict[str, Any]]:
    """Resolve the collector at call time so tests can monkeypatch it."""
    collector = globals().get(f"_collect_{platform}")
    if collector is None:
        raise EnvRegistryError(
            f"unsupported platform {platform!r}; expected one of {PLATFORMS}"
        )
    return collector


def _select_entry(data: dict[str, Any], platform: str, host_id: str | None) -> dict[str, Any]:
    entries = [item for item in data["entries"] if item.get("platform") == platform]
    if host_id:
        entries = [item for item in entries if item.get("host_id") == host_id]
    if not entries:
        raise EnvRegistryError(
            f"no registry entry for platform {platform!r}"
            + (f" host_id {host_id!r}" if host_id else "")
        )
    if len(entries) > 1:
        candidates = ", ".join(sorted(item.get("host_id", "?") for item in entries))
        raise EnvRegistryError(
            f"multiple registry entries for platform {platform!r} ({candidates}); "
            "pass host_id to disambiguate"
        )
    return entries[0]


def verify_environment(
    platform: str,
    registry_path: Path,
    host_id: str | None = None,
    collector: Callable[[], dict[str, Any]] | None = None,
) -> EnvCheckResult:
    """Compare the live machine against its registered entry.

    Raises ``EnvRegistryError`` for registry-level problems (missing
    file, missing/ambiguous entry, unknown platform). Machine-level
    drift is reported through ``mismatches`` with ``ok=False``.
    """
    if platform not in PLATFORMS:
        raise EnvRegistryError(
            f"unsupported platform {platform!r}; expected one of {PLATFORMS}"
        )
    data = load_registry(registry_path)
    entry = _select_entry(data, platform, host_id)
    entry_id = f"{platform}@{entry.get('host_id', '')}"

    collected = collector() if collector is not None else _resolve_collector(platform)()
    result = EnvCheckResult(
        platform=platform,
        entry_id=entry_id,
        collected_at=_now_iso(),
    )

    if not collected.get("available"):
        result.reason = collected.get("reason") or "platform runtime unavailable"
        result.mismatches.append(
            FieldMismatch(field="platform_availability", expected="available", actual=result.reason)
        )
    else:
        pairs: list[tuple[str, str, str]] = [
            (name, str(entry.get(name, "") or ""), str(collected.get(name, "") or ""))
            for name in _COMPARE_FIELDS
        ]
        expected_toolkit = str((entry.get("toolkit") or {}).get("version", "") or "")
        actual_toolkit = str((collected.get("toolkit") or {}).get("version", "") or "")
        pairs.append(("toolkit.version", expected_toolkit, actual_toolkit))
        for name, expected, actual in pairs:
            ok = expected == actual
            result.checked.append(FieldCheck(field=name, expected=expected, actual=actual, ok=ok))
            if not ok:
                result.mismatches.append(
                    FieldMismatch(field=name, expected=expected, actual=actual)
                )
    result.ok = not result.mismatches

    # Record the verification timestamp on the entry (schema field
    # verified_at: "最近一次 verify_environment() 时间").
    entry["verified_at"] = result.collected_at
    entry["last_verify_ok"] = result.ok
    _atomic_write_json(Path(registry_path), data)
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def render_environment_report(registry_path: Path, out_md: Path) -> Path:
    """Render the registry as the paper environment-section table."""
    data = load_registry(registry_path)
    lines = [
        "# 真机环境登记表（REPORT）",
        "",
        "> 由 `scripts/env_registry.py render` 生成；论文环境节直接引用。",
        "",
        "| 平台 | 主机 | 设备 | 驱动 | 工具链 | torch | triton | profiler | 计时独占 | 最近 verify | verify 结果 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in data["entries"]:
        toolkit = entry.get("toolkit") or {}
        verified_at = entry.get("verified_at") or "—"
        last_ok = entry.get("last_verify_ok")
        verdict = "—" if last_ok is None else ("✅" if last_ok else "❌")
        lines.append(
            "| {platform} | {host} | {device} | {driver} | {tk_name} {tk_ver} | {torch_v} | "
            "{triton_v} | {prof} | {exclusive} | {verified} | {verdict} |".format(
                platform=entry.get("platform", ""),
                host=entry.get("host_id", ""),
                device=entry.get("device_name", ""),
                driver=entry.get("driver_version", ""),
                tk_name=toolkit.get("name", ""),
                tk_ver=toolkit.get("version", ""),
                torch_v=entry.get("torch_version", ""),
                triton_v=entry.get("triton_version", "") or "—",
                prof="✅" if entry.get("profiler_available") else "❌",
                exclusive="✅" if entry.get("exclusive_for_timing") else "❌",
                verified=verified_at,
                verdict=verdict,
            )
        )
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to governance/environments/registry.json",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser("register", help="Upsert one environment entry")
    register.add_argument(
        "entry",
        help="Path to a JSON entry file, or an inline JSON object string",
    )

    verify = commands.add_parser("verify", help="Verify the live machine against the registry")
    verify.add_argument("--platform", required=True, choices=PLATFORMS)
    verify.add_argument("--host-id", default=None)

    render = commands.add_parser("render", help="Render REPORT.md from the registry")
    render.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "register":
        raw = args.entry.strip()
        if raw.startswith("{"):
            entry = json.loads(raw)
        else:
            entry = json.loads(Path(raw).read_text(encoding="utf-8"))
        entry_id = register_environment(entry, args.registry)
        print(json.dumps({"entry_id": entry_id, "registry": str(args.registry)}, ensure_ascii=False))
        return 0

    if args.command == "verify":
        result = verify_environment(args.platform, args.registry, host_id=args.host_id)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if result.ok else 1

    if args.command == "render":
        out = args.out or args.registry.parent / "REPORT.md"
        path = render_environment_report(args.registry, out)
        print(json.dumps({"report": str(path)}, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
