"""MUSA platform components.

The implementation is intentionally isolated from the NVIDIA platform.  MCU
metrics use the same normalized SOL keys consumed by the existing roofline and
bottleneck components.
"""

from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import shlex
import subprocess
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from zjlab_agent.measurement.counters.report import (
    ProfileMetadata, ProfileReport, encode_profile_json, profiling_slot, publish_text,
    query_profiler_version,
)
from zjlab_agent.measurement.counters.mcu_table import parse_mcu_metrics as parse_mcu_metrics

from zjlab_agent.artifacts.bundles import MUSA_SOURCE_FILES, write_bundle_files
from zjlab_agent.artifacts.runtime_sources import stage_case_runtime
from zjlab_agent.measurement.benchmark.device_lock import DeviceBenchmarkLock
from zjlab_agent.targets.backends import KernelBundle
from zjlab_agent.targets.backends import extract_kernel_bundle
from zjlab_agent.platform.diagnostics import PlatformBottleneckAnalyzer
from zjlab_agent.platform.initial_verification import InitialKernelVerifier
from zjlab_agent.platform.interfaces import (
    AcceleratorSpecsProvider,
    KernelBenchmarker,
    KernelProfilerBase,
)
from zjlab_agent.platform.worker_pool import OptimizationWorkerPool

_BENCHMARK_SCRIPT = r"""import importlib.util, json, sys, torch
from functools import partial
import torch_musa
from kernel_case_suite import benchmark_cases
try:
    from device_events import measure_event_windows
except ModuleNotFoundError as error:
    if error.name != "device_events":
        raise
    from zjlab_agent.measurement.benchmark.device_events import measure_event_windows

def load(path, name):
    parent = str(__import__("pathlib").Path(path).resolve().parent)
    if parent not in sys.path: sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

problem = load(sys.argv[1], "musa_problem")
optimization_target = getattr(problem, "KERNELAGENT_OPTIMIZATION_TARGET", "forward")
mode = sys.argv[2]
warmup, repeat = int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
measure = partial(measure_event_windows, runtime=torch.musa, warmup=warmup, repeat=repeat)
# Single forward cases need the same contracts as their deterministic verifier.
# load_cases supplies the default case even without get_test_cases().
kernel = load(sys.argv[5], "musa_kernel").kernel_function if mode == "kernel" else None
payload = benchmark_cases(problem, kernel, "musa", optimization_target, measure)
try:
    payload["hardware"] = torch.musa.get_device_name(torch.musa.current_device())
except Exception:
    payload["hardware"] = ""
print(json.dumps(payload, allow_nan=False))
"""


@dataclass
class MusaProfilerMetadata(ProfileMetadata):
    mcu_version: str | None


class MusaProfilerResults(ProfileReport[MusaProfilerMetadata]):
    """MCU metrics and provenance for one round."""


class MusaVerifier(InitialKernelVerifier):
    _native_musa = True

    def verify(
        self,
        kernel_code: str | dict[str, str] | KernelBundle,
        problem_file: Path,
        test_code: list[str],
    ) -> bool:
        if isinstance(kernel_code, KernelBundle):
            payload = kernel_code
        elif isinstance(kernel_code, dict):
            payload = KernelBundle(kernel_code)
        else:
            # OptimizationManager represents native bundles using the same
            # FILE/fenced format sent to the model. Preserve all four files
            # instead of treating the rendered payload as kernel.py source.
            payload = extract_kernel_bundle(kernel_code) or KernelBundle(
                {"kernel.py": kernel_code}
            )
        success, error = self._verify_candidate(payload, problem_file, test_code)
        if not success:
            self.logger.error(
                "Initial MUSA kernel verification failed: %s", error[:500]
            )
        return success


class MusaBenchmarker(KernelBenchmarker):
    """Benchmark through the bundle's own test/benchmark entry point."""

    def __init__(
        self,
        log_dir: Path,
        logger: logging.Logger,
        benchmark_lock: Any,
        warmup: int = 5,
        repeat: int = 20,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.logger = logger
        self.benchmark_lock = benchmark_lock
        self._device_lock = DeviceBenchmarkLock(benchmark_lock)
        self.warmup = warmup
        self.repeat = repeat
        self.last_hardware = ""

    @property
    def _paired_lock_held(self) -> bool:
        return self._device_lock.held_here

    def _run_measurement(
        self, problem_file: Path, mode: str, kernel_file: Path | None = None
    ) -> dict[str, Any]:
        def _fail(reason: str) -> dict[str, Any]:
            # ``time_ms = inf`` keeps the optimizer contract ("worse than any
            # candidate"), while ``error`` makes the failure observable: a
            # caller that gates on measurement quality must not treat an inf
            # timing as a successful measurement.
            self.logger.error("MUSA benchmark failed: %s", reason)
            return {"time_ms": float("inf"), "samples_ms": [], "error": reason}
        self.last_case_measurements = []
        artifacts = self.log_dir / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        script = artifacts / "musa_benchmark.py"
        script.write_text(_BENCHMARK_SCRIPT, encoding="utf-8")
        stage_case_runtime(artifacts, include_device_events=True)
        cmd = [
            sys.executable,
            str(script),
            str(problem_file),
            mode,
            str(self.warmup),
            str(self.repeat),
        ]
        if kernel_file is not None:
            cmd.append(str(kernel_file))
        try:
            with self._device_lock.hold():
                if kernel_file is not None:
                    build = subprocess.run(
                        [sys.executable, "setup.py", "build_ext", "--inplace"],
                        cwd=kernel_file.parent,
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if build.returncode != 0:
                        return _fail(
                            "extension build failed: "
                            + (build.stderr or build.stdout)[-2000:]
                        )
                result = subprocess.run(
                    cmd, cwd=artifacts, capture_output=True, text=True, timeout=600
                )
        except Exception as exc:
            return _fail(f"benchmark subprocess error: {exc}")
        if result.returncode != 0:
            return _fail(
                f"benchmark exited {result.returncode}: {result.stderr[-2000:]}"
            )
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            samples = [float(value) for value in payload["samples_ms"]]
            from zjlab_agent.case_suite import valid_samples
            if not valid_samples(samples, 3):
                raise ValueError("expected three positive finite timing samples")
            if isinstance(payload.get("hardware"), str):
                self.last_hardware = payload["hardware"].strip()
            rows = payload.get("case_measurements", [])
            if not isinstance(rows, list):
                raise ValueError("case_measurements must be a list")
            for row in rows:
                case_samples = row["samples_ms"]
                if not valid_samples(case_samples, 3):
                    raise ValueError("invalid per-case samples")
            self.last_case_measurements = rows
            return {"time_ms": statistics.median(samples), "samples_ms": samples,
                    "case_measurements": rows, "aggregation": payload.get("aggregation", "single_case")}
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return _fail(f"invalid benchmark output: {exc}")

    def _run(
        self, problem_file: Path, mode: str, kernel_file: Path | None = None
    ) -> float:
        return self._run_measurement(problem_file, mode, kernel_file)["time_ms"]

    def _materialize_bundle(self, source: Any, directory: Path) -> Path | None:
        if isinstance(source, KernelBundle):
            bundle = source
        elif isinstance(source, dict):
            bundle = KernelBundle(source)
        else:
            bundle = extract_kernel_bundle(source)
        if bundle is None:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        write_bundle_files(bundle, directory)
        return directory / "kernel.py"

    def benchmark_pair(self, parent, candidate, problem_file):
        from zjlab_agent.measurement_policy import interleaved_pair

        with self._device_lock.hold(strict_release=True):
            paths = []
            for role, source in (("parent", parent), ("candidate", candidate)):
                path = (
                    source if isinstance(source, Path)
                    else self._materialize_bundle(source, self.log_dir / "paired_artifacts" / role)
                )
                if path is None:
                    raise ValueError(
                        "paired MUSA benchmark requires complete native bundles "
                        f"({role} received {type(source).__name__})"
                    )
                paths.append(path)
            before, after = interleaved_pair(
                lambda path: self.benchmark_kernel(path, problem_file), *paths,
            )
            self.last_case_measurements = after.get("case_measurements", [])
            return before, after

    def benchmark_kernel_samples(
        self, kernel_code: Any, problem_file: Path
    ) -> list[float]:
        """Measure three windows after one native build and warmup."""
        path = self._materialize_bundle(kernel_code, self.log_dir / "artifacts")
        if path is None:
            self.logger.error("MUSA benchmark requires a multi-file kernel bundle")
            return []
        return self._run_measurement(problem_file, "kernel", path)["samples_ms"]

    def benchmark_kernel(self, kernel_code: Any, problem_file: Path) -> Any:
        # OptimizationManager passes a rendered bundle and expects a float;
        # OptimizationWorker passes the materialized kernel.py and expects the
        # standard worker result mapping.
        worker_call = isinstance(kernel_code, Path)
        if worker_call:
            kernel_file = kernel_code
            if not all((kernel_file.parent / name).is_file() for name in MUSA_SOURCE_FILES):
                return {
                    "time_ms": float("inf"), "speedup": 0.0, "ptx_hash": None,
                    "error": "MUSA benchmark requires a four-file bundle",
                }
            measurement = self._run_measurement(problem_file, "kernel", kernel_file)
            return {**measurement, "speedup": 1.0, "ptx_hash": None}

        path = self._materialize_bundle(kernel_code, self.log_dir / "artifacts")
        if path is None:
            self.logger.error("MUSA benchmark requires a multi-file kernel bundle")
            return float("inf")
        return self._run(problem_file, "kernel", path)

    def benchmark_pytorch(self, problem_file: Path) -> dict[str, Any]:
        """Worker-facing eager baseline API."""

        return {"time_ms": self.benchmark_reference(problem_file)}

    def benchmark_reference(self, problem_file: Path) -> float:
        return self._run(problem_file, "reference")


class MusaWorkerRunner(OptimizationWorkerPool):
    """Use the shared optimization process pool with MUSA workers.

    The scheduler itself is accelerator-neutral. ``target_platform=musa`` and
    MUSA registry component names are carried in ``worker_kwargs``.
    """

    def __init__(
        self, *args: Any, worker_kwargs: dict[str, Any], **kwargs: Any
    ) -> None:
        worker_kwargs = {
            **worker_kwargs,
            "target_platform": "musa",
            "kernel_backend": "musa",
        }
        super().__init__(*args, worker_kwargs=worker_kwargs, **kwargs)

    def run_workers(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        # torch_musa reads the visible device list before the child starts.
        os.environ.setdefault(
            "MUSA_VISIBLE_DEVICES", ",".join(str(device) for device in self.gpu_ids)
        )
        return super().run_workers(*args, **kwargs)


class MusaAcceleratorSpecsProvider(AcceleratorSpecsProvider):
    def get_specs(self, device_name: str | None = None) -> dict[str, Any]:
        try:
            import torch
            import torch_musa  # noqa: F401

            props = torch.musa.get_device_properties(torch.musa.current_device())
            return {
                "name": device_name or torch.musa.get_device_name(),
                "multi_processor_count": getattr(props, "multi_processor_count", None),
                "total_memory": getattr(props, "total_memory", None),
                "platform": "musa",
            }
        except Exception as exc:
            raise RuntimeError(
                f"Unable to query MUSA device properties: {exc}"
            ) from exc


class MusaBottleneckAnalyzer(PlatformBottleneckAnalyzer):
    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        openai_model: str = "gpt-5",
        gpu_name: str | None = None,
        num_bottlenecks: int = 1,
        roofline_config: Any | None = None,
        **_: Any,
    ) -> None:
        super().__init__(
            logger=logger or logging.getLogger(__name__),
            log_dir=log_dir,
            openai_model=openai_model,
            gpu_name=gpu_name,
            roofline_config=roofline_config,
            num_bottlenecks=num_bottlenecks,
        )

    def _resolve_dependencies(self) -> tuple[Any, dict[str, Any]]:
        from utils.providers import get_model_provider

        specs = MusaAcceleratorSpecsProvider().get_specs(self.gpu_name)
        return get_model_provider(self.openai_model), specs


class MusaKernelProfiler(KernelProfilerBase):
    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        mcu_bin_path: str | None = None,
        ncu_bin_path: str | None = None,
        mcu_timeout_seconds: int = 300,
        mcu_sampling_interval: int | None = None,
        profiling_semaphore: Any | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.log_dir = Path(log_dir or ".").resolve()
        self.artifacts_dir = Path(artifacts_dir or self.log_dir / "artifacts").resolve()
        # ``ncu_bin_path`` is the existing cross-platform OptimizationWorker
        # option. Accept it as an alias so a non-standard MCU installation can
        # be configured without adding a MUSA-only constructor argument to the
        # whole manager stack.
        self.mcu_bin_path = (
            mcu_bin_path or ncu_bin_path or os.getenv("MCU_BIN") or "mcu"
        )
        self.timeout = mcu_timeout_seconds
        configured_interval = (
            mcu_sampling_interval
            if mcu_sampling_interval is not None
            else os.getenv("MUSA_MCU_SAMPLING_INTERVAL")
        )
        self.sampling_interval = (
            int(configured_interval) if configured_interval not in (None, "") else None
        )
        if (
            self.sampling_interval is not None
            and not 1 <= self.sampling_interval <= 65535
        ):
            raise ValueError("MCU sampling interval must be in [1, 65535]")
        self.semaphore = profiling_semaphore

    def _profile_command(
        self,
        wrapper: Path,
        report: Path,
        sampling_interval: int | None = None,
    ) -> list[str]:
        """Build the MCU command and keep each binary report for diagnosis."""

        interval = (
            sampling_interval
            if sampling_interval is not None
            else self.sampling_interval
        )
        command = [
            self.mcu_bin_path,
            "--sections",
            "SpeedOfLight",
            "--page",
            "details",
            "--force-overwrite",
            "--output",
            str(report),
            sys.executable,
            str(wrapper),
        ]
        if interval is not None:
            output_index = command.index("--output")
            command[output_index:output_index] = [
                "--sampling-interval",
                str(interval),
            ]
        return command

    @staticmethod
    def _has_terminal_pfm_failure(output: str) -> bool:
        """Return whether MCU failed inside PFM collection.

        MCU 1.3 may still exit with status 0 after reporting a PFM buffer or
        dump overlap and then print ``No kernels were profiled``.  Replaying
        the same large workload with nearby sampling intervals is expensive
        and, more importantly, cannot repair that collector failure.
        """

        lowered = output.lower()
        return any(
            marker in lowered
            for marker in (
                "pfm buffer overflow",
                "pfm dump overlap",
                "pfm ap overlap",
            )
        )

    @staticmethod
    def _has_terminal_command_failure(output: str) -> bool:
        """Return whether MCU rejected the profiler command itself.

        MCU 1.1.1 may print a command-line error while still exiting with status
        zero.  Treat those messages as terminal so the caller does not mistake
        them for an empty profile and retry the same invalid command with other
        sampling intervals.
        """

        lowered = output.lower()
        return any(
            marker in lowered
            for marker in (
                "unrecognised option",
                "unrecognized option",
                "unknown option",
                "invalid option",
                "missing argument for option",
            )
        )

    def _save_raw_attempt(
        self,
        round_num: int,
        attempt: int,
        cmd: list[str],
        result: subprocess.CompletedProcess[str],
    ) -> Path:
        """Persist MCU console output so intermittent collection can be diagnosed."""

        prefix = self.log_dir / f"round{round_num:03d}_mcu_attempt{attempt}"
        prefix.with_suffix(".command.txt").write_text(
            shlex.join(cmd) + "\n", encoding="utf-8"
        )
        prefix.with_suffix(".stdout.txt").write_text(
            result.stdout or "", encoding="utf-8"
        )
        prefix.with_suffix(".stderr.txt").write_text(
            result.stderr or "", encoding="utf-8"
        )
        return prefix

    @staticmethod
    def _profile_hash(kernel_file: Path, problem_file: Path) -> str:
        digest = hashlib.sha256()
        for name in MUSA_SOURCE_FILES:
            path = kernel_file.parent / name
            if path.is_file():
                digest.update(name.encode("utf-8"))
                digest.update(b"\0")
                digest.update(path.read_bytes())
                digest.update(b"\0")
        digest.update(b"problem.py\0")
        digest.update(problem_file.read_bytes())
        return digest.hexdigest()

    def _cache_path(self, kernel_file: Path, problem_file: Path) -> Path:
        root = Path(
            os.getenv(
                "MUSA_MCU_CACHE_DIR",
                str(Path.cwd() / ".kernelagent" / "mcu_profiles"),
            )
        )
        return root / f"{self._profile_hash(kernel_file, problem_file)}.json"

    def _load_cached_profile(
        self, kernel_file: Path, problem_file: Path, round_num: int
    ) -> MusaProfilerResults | None:
        path = self._cache_path(kernel_file, problem_file)
        if not path.is_file():
            return None
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            metrics = cached["metrics"]
            if not isinstance(metrics, dict) or not metrics:
                return None
            self.logger.warning(
                "Using source-hash-matched MCU profile cache after live profiling failed: %s",
                path,
            )
            return MusaProfilerResults(
                pd.DataFrame(cached.get("rows", [])),
                metrics,
                MusaProfilerMetadata(
                    str(kernel_file),
                    str(problem_file),
                    round_num,
                    datetime.now(timezone.utc).isoformat(),
                    cached.get("mcu_version"),
                ),
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _save_cached_profile(
        self, kernel_file: Path, problem_file: Path, parsed: MusaProfilerResults
    ) -> None:
        path = self._cache_path(kernel_file, problem_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_hash": self._profile_hash(kernel_file, problem_file),
            "metrics": parsed.metrics,
            "rows": parsed.metrics_df.to_dict(orient="records"),
            "mcu_version": parsed.metadata.mcu_version,
        }
        publish_text(path, encode_profile_json(payload))

    def _version(self) -> str | None:
        try:
            output = query_profiler_version(self.mcu_bin_path)
            return next(iter(output.splitlines()), None)
        except Exception:
            return None

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = 3,
    ) -> MusaProfilerResults | None:
        from zjlab_agent.measurement.ncu.ncu_wrapper_factory import (  # noqa: E501
            NCUWrapperFactory,
        )

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        setup_file = kernel_file.parent / "setup.py"
        if setup_file.is_file():
            try:
                build = subprocess.run(
                    [sys.executable, "setup.py", "build_ext", "--inplace"],
                    cwd=kernel_file.parent,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                if build.returncode != 0:
                    self.logger.warning(
                        "MCU extension build failed: %s",
                        (build.stderr or build.stdout)[-4000:],
                    )
                    return None
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.logger.warning("MCU extension build failed: %s", exc)
                return None
        wrapper = NCUWrapperFactory(self.logger).create_ncu_wrapper(
            kernel_file,
            problem_file,
            self.artifacts_dir,
            target_platform="musa",
        )
        with profiling_slot(self.semaphore, timeout=900) as acquired:
            if not acquired:
                return None
            # Use MCU's documented default first.  For non-PFM failures, retry
            # with progressively coarser sampling.  Explicit configuration is
            # authoritative, but retries must only increase the interval.
            retry_intervals: list[int | None] = [self.sampling_interval]
            if self.sampling_interval is None:
                retry_intervals.extend([1000, 10000])
            else:
                retry_intervals.extend(
                    [
                        max(1, min(65535, self.sampling_interval * 2)),
                        max(1, min(65535, self.sampling_interval * 10)),
                    ]
                )
            for attempt, sampling_interval in enumerate(
                retry_intervals[: max(1, max_retries)]
            ):
                try:
                    report = self.log_dir / (
                        f"round{round_num:03d}_mcu_attempt{attempt + 1}.mcu-rep"
                    )
                    cmd = self._profile_command(
                        wrapper, report, sampling_interval=sampling_interval
                    )
                    result = subprocess.run(
                        cmd,
                        cwd=self.artifacts_dir,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                    )
                    raw_prefix = self._save_raw_attempt(
                        round_num, attempt + 1, cmd, result
                    )
                    combined_output = "\n".join(
                        part for part in (result.stdout, result.stderr) if part
                    )
                    if result.returncode != 0:
                        raise RuntimeError(combined_output)
                    if "application returned an error code" in combined_output.lower():
                        self.logger.error(
                            "MCU target application failed before profiling; "
                            "sampling retries cannot fix it. Raw output: %s.*: %s",
                            raw_prefix,
                            combined_output[-2000:],
                        )
                        return None
                    if self._has_terminal_pfm_failure(combined_output):
                        self.logger.error(
                            "MCU PFM collection failed (buffer/dump overlap); "
                            "stopping sampling retries and falling back. "
                            "Raw output: %s.*",
                            raw_prefix,
                        )
                        return self._load_cached_profile(
                            kernel_file, problem_file, round_num
                        )
                    if self._has_terminal_command_failure(combined_output):
                        self.logger.error(
                            "MCU rejected the profiler command; sampling retries "
                            "cannot fix it. Raw output: %s.*: %s",
                            raw_prefix,
                            combined_output[-2000:],
                        )
                        return None
                    frame, metrics = parse_mcu_metrics(combined_output)
                    if not metrics:
                        raise ValueError(
                            "MCU output contained no parseable metrics; "
                            f"raw output saved to {raw_prefix}.*"
                        )
                    # The optimization pipeline consumes profiler metrics as
                    # ``kernel_name -> metric mapping`` (the same shape NCU
                    # returns), while parse_mcu_metrics intentionally exposes
                    # a flat mapping for standalone callers.
                    nested_metrics = {kernel_file.stem: metrics}
                    parsed = MusaProfilerResults(
                        frame,
                        nested_metrics,
                        MusaProfilerMetadata(
                            str(kernel_file),
                            str(problem_file),
                            round_num,
                            datetime.now(timezone.utc).isoformat(),
                            self._version(),
                        ),
                    )
                    output = self.log_dir / f"round{round_num:03d}_mcu_metrics.json"
                    parsed.save(output)
                    self._save_cached_profile(kernel_file, problem_file, parsed)
                    return parsed
                except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
                    self.logger.warning(
                        "MCU profiling attempt %d (sampling interval %s) failed: %s",
                        attempt + 1,
                        sampling_interval
                        if sampling_interval is not None
                        else "default",
                        exc,
                    )
            return self._load_cached_profile(kernel_file, problem_file, round_num)
