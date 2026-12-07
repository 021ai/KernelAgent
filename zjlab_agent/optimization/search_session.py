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

"""Optimization Manager for parallel kernel optimization.

This module provides the OptimizationManager class that orchestrates
parallel kernel optimization using pluggable search strategies:
- beam_search: Maintain top-N kernels, explore M bottlenecks each
- greedy: Simple single-best optimization

Example:
    >>> manager = OptimizationManager(
    ...     strategy="beam_search",
    ...     num_workers=4,
    ...     strategy_config={"num_top_kernels": 2, "num_bottlenecks": 2},
    ... )
    >>> result = manager.run_optimization(
    ...     initial_kernel=kernel_code,
    ...     problem_file=Path("problem.py"),
    ...     test_code=test_file.read_text(),
    ...     max_rounds=20,
    ... )
"""

import logging
import hashlib
import json
import math
import statistics
import multiprocessing as mp
import tempfile
from uuid import uuid4
from pathlib import Path
from typing import Any

from zjlab_agent.platform.device_visibility import cuda_device_ids
from zjlab_agent.platform.mp_context import primitives_for
from zjlab_agent.platform.worker_pool import WorkerLaunchSettings
from zjlab_agent.optimization.search.archive.json_db import (
    JSONProgramDatabase,
)
from zjlab_agent.optimization.search.archive.models import (
    ProgramEntry,
    program_result_row,
)
from zjlab_agent.optimization.search.round_feedback import (
    ImprovementProfile,
    collect_worker_feedback,
    log_round_winner,
)
from zjlab_agent.optimization.search.policies import SearchStrategy, create_strategy
from zjlab_agent.optimization.round_contracts import CandidateRequest, RoundBudget, WorkerOutcome
from utils.config_injectable import config_injectable
from zjlab_agent.artifacts.run_logging import run_logger
from zjlab_agent.experience.evidence import normalize_claims
from zjlab_agent.experience.signature import declared_execution_direction
from zjlab_agent.experience import (
    ExperienceRecord,
    SQLiteExperienceStore,
    build_operator_signature,
    collect_environment,
    format_experience_context,
)
from zjlab_agent.task_contract import attach_to_environment, build_task_contract


def _validate_target_improvement_pct(value: float | None) -> float | None:
    """Validate and normalize an optional initial-kernel improvement target."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("target_improvement_pct must be a number between 0 and 100")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0 or normalized > 100:
        raise ValueError("target_improvement_pct must be greater than 0 and at most 100")
    return normalized


def _experience_direction(problem_description: str) -> str:
    """Read the bridge's explicit optimization target, never infer from code text."""
    return declared_execution_direction(problem_description) or "unknown"


def _target_improvement_reached(
    initial_time_ms: float, best_time_ms: float, target_pct: float
) -> bool:
    """Return whether a verified best runtime reaches the initial-kernel target."""
    if not math.isfinite(initial_time_ms) or initial_time_ms <= 0:
        return False
    if not math.isfinite(best_time_ms) or best_time_ms <= 0:
        return False
    target_time_ms = initial_time_ms * (1 - target_pct / 100)
    return best_time_ms <= target_time_ms or math.isclose(
        best_time_ms, target_time_ms, rel_tol=1e-12, abs_tol=1e-12
    )


# Manager-level component keys resolved by the registry
_MANAGER_LEVEL_KEYS = {"verifier", "benchmarker", "worker_runner"}


@config_injectable
class OptimizationManager(WorkerLaunchSettings):
    """Manages parallel kernel optimization with pluggable strategies.

    Supports:
    - beam_search: Current default (top-N kernels × M bottlenecks)
    - greedy: Simple single-best optimization

    Platform-specific behaviour (verification, benchmarking, worker
    orchestration) is delegated to injectable components that implement
    :class:`KernelVerifier`, :class:`KernelBenchmarker`, and
    :class:`WorkerRunner`.  When these are not supplied the default
    NVIDIA / CUDA implementations are used.
    """

    def __init__(
        self,
        strategy: str = "beam_search",
        num_workers: int = 4,
        max_rounds: int = 10,
        log_dir: Path | str | None = None,
        database_path: Path | str | None = None,
        strategy_config: dict[str, Any] | None = None,
        openai_model: str = "claude-opus-4.5",
        high_reasoning_effort: bool = True,
        bottleneck_override: str | None = None,
        platform: dict[str, str] | str | None = None,
        gpu_ids: list[int] | None = None,
        experience_db_path: Path | str | None = None,
        enable_experience_memory: bool = True,
        log_stream=None,
        **worker_kwargs: Any,
    ):
        """Initialize the optimization manager.

        Args:
            strategy: Search strategy name ("beam_search" or "greedy")
            num_workers: Number of parallel workers
            max_rounds: Maximum optimization rounds
            log_dir: Directory for logs and artifacts
            database_path: Path for program database JSON file
            strategy_config: Strategy-specific configuration
            openai_model: Model name for LLM optimization
            high_reasoning_effort: Whether to use high reasoning effort
            bottleneck_override: Pre-computed bottleneck category to skip LLM analysis
            platform: Platform component config.  Can be:
                - ``None`` — use ``"nvidia"`` for all components (default)
                - a string like ``"nvidia"`` — shorthand for all components
                - a dict like ``{"verifier": "nvidia", ...}`` — per-component
            log_stream: Optional stream for live manager log output
            **worker_kwargs: Additional kwargs passed to OptimizationWorker
        """
        self.max_rounds = max_rounds
        self.log_dir = (
            Path(log_dir) if log_dir else Path(tempfile.mkdtemp(prefix="opt_"))
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)

        super().__init__(openai_model, high_reasoning_effort, bottleneck_override)
        self.worker_kwargs = worker_kwargs
        self.experience_store = None
        if enable_experience_memory:
            import os

            experience_path = experience_db_path or os.getenv(
                "KERNEL_AGENT_EXPERIENCE_DB",
                str(Path.cwd() / ".kernelagent" / "experiences.sqlite3"),
            )
            self.experience_store = SQLiteExperienceStore(experience_path)
        self._active_experience_signature = None

        # Store template overrides (also stays in worker_kwargs for forwarding)
        self.templates_config = worker_kwargs.get("templates")

        # Setup logging
        self.logger = self._setup_logging(log_stream)

        # Initialize database
        db_path = (
            Path(database_path)
            if database_path
            else self.log_dir / "program_database.json"
        )
        self.database = JSONProgramDatabase(db_path)

        # Initialize strategy
        self.strategy = self._create_strategy(
            strategy, strategy_config or {}, num_workers
        )

        # Forward the strategy's bottleneck-fanout knob to workers so the
        # ``BottleneckAnalyzer`` actually requests that many ranked
        # bottlenecks from the LLM.  Without this, the strategy spawns N
        # workers per parent (with bottleneck_id ∈ {1..N}) but the analyzer
        # always returns 1, and workers with id>1 silently fall back to id=1.
        if (
            strategy_config
            and "num_bottlenecks" in strategy_config
            and "num_bottlenecks_to_request" not in self.worker_kwargs
        ):
            self.worker_kwargs["num_bottlenecks_to_request"] = strategy_config[
                "num_bottlenecks"
            ]

        # Validate worker count
        if num_workers != self.strategy.num_workers_needed:
            raise ValueError(
                f"Strategy '{strategy}' requires {self.strategy.num_workers_needed} "
                f"workers, got {num_workers}. Adjust num_workers or strategy_config."
            )

        self.num_workers = num_workers

        self._configure_device_locks(platform, gpu_ids)

        # Shared history across beam search iterations
        self.shared_history: list[
            dict
        ] = []  # List of serialized OptimizationAttempt dicts
        self.shared_reflexions: list[dict] = []  # List of serialized Reflexion dicts
        self.history_size: int = 10  # Max history entries to pass to workers

        # Per-parent baseline NCU/roofline cache, keyed by program_id.
        # Populated in _run_workers; shared across all sibling workers of the
        # same round (and surviving across rounds for beam members that stick).
        self._baseline_profile_cache: dict[str, dict[str, Any] | None] = {}

        # ── Platform components (resolved from registry) ─────────
        self._resolve_platform(platform)

        self.logger.info(
            f"OptimizationManager initialized: strategy={strategy}, "
            f"workers={num_workers}, gpus={self.gpu_ids}"
        )

    # ------------------------------------------------------------------
    # Platform resolution
    # ------------------------------------------------------------------

    def _configure_device_locks(
        self, selection: dict[str, str] | str | None, gpu_ids: list[int] | None,
    ) -> None:
        from zjlab_agent.platform.registry import registry

        requested = self.worker_kwargs.get("target_platform", "cuda")
        target = registry.worker_platform(selection, requested)
        self.gpu_ids = list(gpu_ids) if gpu_ids else cuda_device_ids()
        self._mp_primitives = primitives_for(target)
        self.gpu_locks = {device: self._mp_primitives.Lock() for device in self.gpu_ids}
        # Each device serializes benchmarking and profiling with the same lock.
        primary_lock = self.gpu_locks[self.gpu_ids[0]]
        self.benchmark_lock = self.profiling_semaphore = primary_lock

    def _resolve_platform(self, platform: dict[str, str] | str | None) -> None:
        """Resolve platform components from the :mod:`platform.registry`.

        Manager-level components (``verifier``, ``benchmarker``,
        ``worker_runner``) are instantiated and stored on *self*.
        Worker-level component names are forwarded to worker processes
        via ``self.worker_kwargs["platform_config"]`` so each worker
        can resolve its own instances from the registry.

        Additionally, the manager resolves its *own* ``profiler`` and
        ``roofline_analyzer`` instances (without removing them from the
        worker config) so it can profile baseline kernels once per round
        and share the result across sibling workers.
        """
        from zjlab_agent.platform.registry import registry

        config = registry.expand_selection(platform)

        # Split manager vs worker keys
        mgr_config = {k: v for k, v in config.items() if k in _MANAGER_LEVEL_KEYS}
        worker_config = {
            k: v for k, v in config.items() if k not in _MANAGER_LEVEL_KEYS
        }

        # Worker runners receive worker_kwargs during their own construction.
        # Populate platform_config first; MusaWorkerRunner intentionally copies
        # that mapping while adding its target/backend defaults.
        if worker_config:
            self.worker_kwargs["platform_config"] = worker_config

        # Resolve manager-level components (shared kwargs bag is
        # filtered per-factory by the registry)
        components = registry.create_from_config(
            mgr_config,
            log_dir=self.log_dir,
            logger=self.logger,
            benchmark_lock=self.benchmark_lock,
            profiling_semaphore=self.profiling_semaphore,
            worker_kwargs=self.worker_kwargs,
            gpu_ids=self.gpu_ids,
            gpu_locks=self.gpu_locks,
            **self.launch_settings(),
        )
        self.verifier = components["verifier"]
        self.benchmarker = components["benchmarker"]
        self.worker_runner = components["worker_runner"]
        # Some runners (notably MUSA) fill in their target/backend defaults
        # in a copied kwargs mapping. Keep the manager's experience namespace
        # aligned with the actual worker configuration.
        runner_kwargs = getattr(self.worker_runner, "worker_kwargs", None)
        if isinstance(runner_kwargs, dict):
            for key in ("target_platform", "kernel_backend"):
                if key in runner_kwargs:
                    self.worker_kwargs[key] = runner_kwargs[key]

        # Resolve a manager-owned profiler + roofline_analyzer for the
        # baseline-caching step.  These coexist with the worker-level
        # instances (workers still build their own from ``worker_config``).
        self._mgr_profiler: Any | None = None
        self._mgr_roofline: Any | None = None
        for key, setter_attr in (
            ("profiler", "_mgr_profiler"),
            ("roofline_analyzer", "_mgr_roofline"),
        ):
            impl_name = config.get(key)
            if impl_name and registry.has(key, impl_name):
                try:
                    setattr(
                        self,
                        setter_attr,
                        registry.create(
                            key,
                            impl_name,
                            logger=self.logger,
                            log_dir=self.log_dir,
                            artifacts_dir=self.log_dir / "baseline_profiles",
                            profiling_semaphore=self.profiling_semaphore,
                        ),
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Failed to create manager-level {key}: {e}. "
                        f"Baseline NCU caching disabled; workers will profile "
                        f"their baselines individually."
                    )

        # Worker-level config was propagated before runner construction so
        # copied kwargs mappings also retain it.

    # ------------------------------------------------------------------
    # Logging / strategy helpers (unchanged)
    # ------------------------------------------------------------------

    def _setup_logging(self, stream=None) -> logging.Logger:
        display_format = (
            "%(message)s" if stream is None else "%(asctime)s - %(levelname)s - %(message)s"
        )
        return run_logger(
            "OptimizationManager", self.log_dir / "manager.log",
            console_format=display_format, stream=stream,
        )

    def _create_strategy(
        self, name: str, config: dict[str, Any], num_workers: int
    ) -> SearchStrategy:
        return create_strategy(name, config, self.database, self.logger)

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def run_optimization(
        self,
        initial_kernel: str,
        problem_file: Path | str,
        test_code: str | list[str],
        max_rounds: int | None = None,
        target_improvement_pct: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run optimization with the configured strategy.

        Args:
            initial_kernel: Starting kernel code
            problem_file: Path to problem.py defining Model and get_inputs()
            test_code: Test code for correctness verification. Can be a single
                string or a list.
            max_rounds: Override max_rounds (optional)
            target_improvement_pct: Stop after a completed round reaches this
                percentage improvement over the initial kernel.
            **kwargs: Additional kwargs (reserved for future use)

        Returns:
            Dict with:
                - success: bool
                - kernel_code: str | None
                - best_time_ms: float
                - total_rounds: int
                - top_kernels: list[dict]
        """
        max_rounds = max_rounds or self.max_rounds
        target_improvement_pct = _validate_target_improvement_pct(
            target_improvement_pct
        )
        problem_file = Path(problem_file)
        problem_description = problem_file.read_text(encoding="utf-8")
        self._active_reference_source_digest = hashlib.sha256(
            problem_description.encode("utf-8")
        ).hexdigest()
        self._active_experience_direction = _experience_direction(
            problem_description
        )
        # M1.1: retain the problem text for the contract attribution block
        # attached to experience records (see _record_* methods).
        self._active_problem_description = problem_description
        self._active_reference_source = None
        self._active_experience_signature = build_operator_signature(
            problem_description,
        )
        self._experience_session_id = uuid4().hex
        self._experience_retrieval_id = None
        # A manager may be reused for another operator. Never carry its old
        # cross-task prompt into a new run with zero retrieval hits.
        self.worker_kwargs.pop("experience_context", None)
        runner_kwargs = getattr(self.worker_runner, "worker_kwargs", None)
        if isinstance(runner_kwargs, dict):
            runner_kwargs.pop("experience_context", None)
        # Normalize test_code to list
        if isinstance(test_code, str):
            test_code = [test_code]
        from ..case_suite import suite_test, SUITE_MARKER
        test_code = [code for code in test_code if SUITE_MARKER not in code]
        verification_direction = self._active_experience_direction
        if verification_direction == "unknown":
            verification_direction = "forward"
        companion = suite_test(
            problem_description, verification_direction,
            self.worker_kwargs.get("target_platform", "cuda"),
        )
        if companion:
            test_code.append(companion)
            self.logger.info("Optimization and historical seed verification require the full explicit case suite")
        self._experience_test_hash = hashlib.sha256(
            json.dumps(test_code, sort_keys=True).encode()
        ).hexdigest()

        self.logger.info("=" * 80)
        self.logger.info("STARTING OPTIMIZATION")
        self.logger.info("=" * 80)

        # Initialize strategy with starting kernel
        initial_entry = ProgramEntry.seed("initial", initial_kernel, str(problem_file))
        self.strategy.initialize(initial_entry)

        # Verify initial kernel correctness before investing in benchmarks/optimization
        if not self.verifier.verify(initial_kernel, problem_file, test_code):
            return {
                "success": False,
                "kernel_code": None,
                "best_time_ms": float("inf"),
                "total_rounds": 0,
                "top_kernels": [],
                "error": "Initial kernel failed correctness verification",
            }

        # Probe the reference graph only after the starting kernel has passed
        # the current problem's correctness verification.
        self._active_experience_signature = build_operator_signature(
            problem_description, trace_graph=True,
        )

        # Measure both references before candidate work starts.
        pytorch_baseline = self.benchmarker.benchmark_reference(problem_file)
        pytorch_compile_time = self.benchmarker.benchmark_reference_compiled(problem_file)

        # Benchmark the initial kernel
        initial_samples = self._benchmark_initial_kernel_samples(
            initial_kernel, problem_file
        )
        initial_kernel_time = (
            statistics.median(initial_samples) if initial_samples else float("inf")
        )
        measured_hardware = getattr(getattr(self, "benchmarker", None), "last_hardware", "")
        self._active_experience_hardware = (
            measured_hardware or self.worker_kwargs.get("hardware", "")
        )
        self._active_experience_hardware_source = (
            "benchmark" if measured_hardware else "declared" if
            self._active_experience_hardware else "unknown"
        )
        # Text retrieval needs the verified graph and the measured device,
        # rather than the initial prose-only approximation.
        if self.experience_store is not None:
            experiences = self.experience_store.retrieve(
                self._active_experience_signature,
                platform=self.worker_kwargs.get("target_platform", "cuda"),
                kernel_backend=self.worker_kwargs.get("kernel_backend", "triton"),
                stage="optimization", limit=4,
                hardware=self._active_experience_hardware,
                direction=self._active_experience_direction,
            )
            self._experience_retrieval_id = self.experience_store.log_retrieval(
                session_id=self._experience_session_id, stage="optimization",
                signature=self._active_experience_signature, records=experiences,
                direction=self._active_experience_direction,
            )
            context = format_experience_context(experiences)
            if context:
                self.worker_kwargs["experience_context"] = context
                if isinstance(runner_kwargs, dict):
                    runner_kwargs["experience_context"] = context
                self.logger.info("Loaded %d relevant cross-task experiences (%d connected graph regions)",
                                 len(experiences), sum(r.retrieval_match == "substructure" and bool(r.graph_match_evidence) for r in experiences))
        # The strategy was initialized before hardware benchmarking. Update its
        # initial entry so first-round improvement is computed against the real
        # baseline rather than inf (which otherwise renders as nan%).
        initial_entry.metrics.time_ms = initial_kernel_time

        initial_entry, historical_seed_id, historical_seed_time_ms = (
            self._retest_historical_seeds(initial_entry, problem_file, test_code, initial_samples)
        )
        round_num, target_reached, best_mcu_profile = self._run_search_rounds(
            initial_entry, problem_file, test_code, max_rounds, pytorch_baseline,
            initial_kernel_time, target_improvement_pct,
        )

        # Return best result
        best = self.strategy.get_best_program()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("OPTIMIZATION COMPLETE")
        self.logger.info("=" * 80)

        if best:
            self.logger.info(f"Best time: {best.metrics.time_ms:.4f}ms")
            if initial_kernel_time != float("inf") and best.metrics.time_ms > 0:
                speedup = initial_kernel_time / best.metrics.time_ms
                self.logger.info(f"Speedup vs initial kernel: {speedup:.2f}x")
            if pytorch_baseline != float("inf") and best.metrics.time_ms > 0:
                speedup_pt = pytorch_baseline / best.metrics.time_ms
                self.logger.info(f"Speedup vs PyTorch eager: {speedup_pt:.2f}x")

        if self.experience_store is not None:
            retrieval_id = getattr(self, "_experience_retrieval_id", None)
            if retrieval_id:
                self.experience_store.set_retrieval_outcome(retrieval_id, {
                    "success": best is not None and best.metrics.time_ms != float("inf"),
                    "best_time_ms": best.metrics.time_ms if best else None,
                    "initial_kernel_time_ms": initial_kernel_time,
                    "rounds": round_num,
                })

        return {
            "success": best is not None and best.metrics.time_ms != float("inf"),
            "kernel_code": best.kernel_code if best else None,
            "best_time_ms": best.metrics.time_ms if best else float("inf"),
            "total_rounds": round_num,
            "pytorch_baseline_ms": pytorch_baseline,
            "pytorch_compile_ms": pytorch_compile_time,
            "initial_kernel_time_ms": initial_kernel_time,
            "historical_seed_id": historical_seed_id,
            "historical_seed_time_ms": historical_seed_time_ms,
            "target_reached": target_reached,
            "target_improvement_pct": target_improvement_pct,
            "termination_reason": (
                "target_improvement_reached" if target_reached else None
            ),
            **({
                "bottleneck": best_mcu_profile.get("bottleneck"),
                "compute_sol_pct": best_mcu_profile.get("compute_sol_pct"),
                "memory_sol_pct": best_mcu_profile.get("memory_sol_pct"),
            } if best_mcu_profile else {}),
            "top_kernels": [program_result_row(entry) for entry in self.database.get_top_k(5)],
        }

    def _retest_historical_seeds(
        self,
        initial_entry: ProgramEntry,
        problem_file: Path,
        test_code: list[str],
        initial_samples: list[float],
    ) -> tuple[ProgramEntry, int | None, float | None]:
        """Adopt a compatible historical seed after verifying and measuring it."""
        # Historical timing is only a ranking hint. Reverify and remeasure a
        # strictly matching old implementation before it can replace this
        # session's freshly generated starting point.
        initial_kernel = initial_entry.kernel_code
        initial_kernel_time = initial_entry.metrics.time_ms
        if (
            self.experience_store is None
            or not math.isfinite(initial_kernel_time)
            or initial_kernel_time <= 0
        ):
            return initial_entry, None, None
        historical_seed_id = None
        historical_seed_time_ms = None
        target_platform = self.worker_kwargs.get("target_platform", "cuda")
        kernel_backend = self.worker_kwargs.get("kernel_backend", "triton")
        candidates = self.experience_store.search_measured_implementations(
            self._active_experience_signature,
            target_platform, kernel_backend,
            direction=self._active_experience_direction,
            hardware=self._active_experience_hardware,
            limit=2,
        )
        # Take the snapshot before adding this run's starting point; it is
        # not a historical candidate and must not consume the top-k slots.
        self._record_measured_start(
            initial_kernel, initial_kernel_time,
            "Benchmarked verified starting kernel",
            samples_ms=initial_samples,
        )
        current_hash = hashlib.sha256(initial_kernel.encode("utf-8")).hexdigest()
        best_time = initial_kernel_time
        for candidate in candidates:
            event_id = self.experience_store.log_retrieval(
                session_id=self._experience_session_id,
                stage="optimization_seed",
                signature=self._active_experience_signature,
                records=[], seeds=[candidate],
                direction=self._active_experience_direction,
            )
            match_evidence = {
                "candidate_match": candidate.candidate_match,
                "text_contract_match": candidate.candidate_text_match,
                "graph_contract_match": candidate.candidate_graph_match,
            }
            if candidate.source_hash == current_hash:
                self.experience_store.set_retrieval_outcome(event_id, {
                    **match_evidence,
                    "decision": "same_source",
                    "verified": None,
                    "adopted": False,
                    "historical_time_ms": candidate.kernel_time_ms,
                    "remeasured_time_ms": None,
                })
                continue
            candidate_time = None
            candidate_samples: list[float] = []
            parent_samples: list[float] = []
            measured_cases = []
            pair_fn = None
            from ..measurement_policy import compare
            comparison = compare([], [])
            trial_error = None
            try:
                verified = self.verifier.verify(
                    candidate.kernel_code, problem_file, test_code
                )
                if verified:
                    pair_fn = getattr(self.benchmarker, "benchmark_pair", None)
                    if callable(pair_fn):
                        parent_result, candidate_result = pair_fn(
                            initial_entry.kernel_code, candidate.kernel_code, problem_file)
                        from ..case_suite import measurement_is_covered, paired_cases
                        measured_cases = paired_cases(parent_result, candidate_result)
                        checked = getattr(getattr(self, "verifier", None), "last_case_results", [])
                        rows = candidate_result.get("case_measurements", [])
                        covered = (not (rows or checked) or measurement_is_covered(rows, checked))
                        parent_samples = parent_result.get("samples_ms", [])
                        candidate_samples = candidate_result.get("samples_ms", []) if covered else []
                        comparison = candidate_result.get("comparison") or compare([], [])
                        if not covered:
                            comparison = {**comparison, "adopt": False, "reason": "verification_coverage_mismatch"}
                    else:
                        candidate_samples = self._benchmark_initial_kernel_samples(
                            candidate.kernel_code, problem_file
                        )
                    if candidate_samples:
                        candidate_time = statistics.median(candidate_samples)
            except Exception as exc:
                verified = False
                trial_error = str(exc)
                self.logger.warning(
                    "Historical implementation %s could not be retested: %s",
                    candidate.id, exc,
                )
            usable = (verified and isinstance(candidate_time, (int, float))
                      and math.isfinite(candidate_time) and candidate_time > 0)
            if usable:
                self._record_measured_start(
                    candidate.kernel_code, candidate_time,
                    "Reverified historical implementation",
                    parent_ref=candidate.id,
                    hardware=self._active_experience_hardware,
                    samples_ms=candidate_samples,
                    baseline_samples_ms=parent_samples,
                    comparison=comparison,
                    case_measurements=measured_cases if callable(pair_fn) else None,
                )
            adopted = bool(usable and comparison.get("adopt") and candidate_time < best_time)
            decision = (
                "trial_error" if trial_error else
                "verification_failed" if not verified else
                "invalid_benchmark" if not usable else
                "adopted" if adopted else
                "inconclusive" if comparison.get("status") == "inconclusive" else "not_faster"
            )
            self.experience_store.set_retrieval_outcome(event_id, {
                "verified": verified,
                **match_evidence,
                "decision": decision,
                "error": trial_error,
                "historical_time_ms": candidate.kernel_time_ms,
                "remeasured_time_ms": candidate_time if usable else None,
                "remeasured_samples_ms": candidate_samples,
                "adopted": adopted,
                "comparison": comparison,
                "remeasured_parent_samples_ms": parent_samples,
            })
            if adopted:
                best_time = candidate_time
                historical_seed_id = candidate.id
                historical_seed_time_ms = candidate_time
                initial_entry = ProgramEntry.seed(
                    "historical_initial", candidate.kernel_code, str(problem_file),
                    time_ms=candidate_time,
                )
        if historical_seed_id is not None:
            self.strategy.initialize(initial_entry)
            self.logger.info(
                "Starting from reverified historical implementation %s "
                "(%.4f ms vs fresh %.4f ms)",
                historical_seed_id, historical_seed_time_ms,
                initial_kernel_time,
            )
        return initial_entry, historical_seed_id, historical_seed_time_ms

    def _run_search_rounds(
        self,
        initial_entry: ProgramEntry,
        problem_file: Path,
        test_code: list[str],
        max_rounds: int,
        pytorch_baseline: float,
        initial_kernel_time: float,
        target_improvement_pct: float | None,
    ) -> tuple[int, bool, dict[str, Any] | None]:
        """Run strategy rounds and track the profile of the best improvement."""
        improvement = ImprovementProfile(initial_entry.metrics.time_ms)

        # Round loop
        round_num = 0
        target_reached = bool(
            target_improvement_pct is not None
            and _target_improvement_reached(
                initial_kernel_time, initial_entry.metrics.time_ms,
                target_improvement_pct,
            )
        )
        if target_reached:
            self.logger.info("Target improvement reached by historical starting point")
        for round_num in RoundBudget(max_rounds).rounds() if not target_reached else ():
            self.logger.info("")
            self.logger.info(f"{'=' * 20} ROUND {round_num}/{max_rounds} {'=' * 20}")

            # 1. Get candidates from strategy
            candidates = self.strategy.select_candidates(round_num)
            if not candidates:
                self.logger.warning("No candidates to explore, terminating")
                break

            # 2. Spawn workers
            results = self._run_workers(
                candidates,
                round_num,
                problem_file,
                test_code,
                pytorch_baseline,
            )

            initial_profile = (
                self._baseline_profile_cache.get(initial_entry.program_id)
                if improvement.profile is None else None
            )
            improvement.observe(results, initial_profile)
            self._record_experiences(results)
            self.strategy.update_with_results(results, round_num)
            log_round_winner(self.logger, round_num, results)

            if target_improvement_pct is not None:
                best_so_far = self.strategy.get_best_program()
                if best_so_far is not None and _target_improvement_reached(
                    initial_kernel_time,
                    best_so_far.metrics.time_ms,
                    target_improvement_pct,
                ):
                    target_reached = True
                    self.logger.info(
                        "Target improvement %.2f%% reached after round %d",
                        target_improvement_pct, round_num,
                    )
                    break
        return round_num, target_reached, improvement.profile

    def _record_experiences(self, results: list[dict[str, Any]]) -> None:
        if self.experience_store is None or self._active_experience_signature is None:
            return
        platform = self.worker_kwargs.get("target_platform", "cuda")
        kernel_backend = self.worker_kwargs.get("kernel_backend", "triton")
        for result in results:
            attempt = result.get("attempt") or {}
            # result.kernel_code is best-so-far and may have been rolled back.
            # Attempt metrics must be attached to the measured candidate only.
            kernel_code = result.get("attempt_kernel_code")
            if not kernel_code or not attempt:
                continue
            verified = bool(attempt.get("passed_verification"))
            improved = bool(attempt.get("is_improvement"))
            measured_time = attempt.get("time_after_ms")
            if verified and (
                not isinstance(measured_time, (int, float))
                or isinstance(measured_time, bool)
                or not math.isfinite(measured_time)
                or measured_time <= 0
            ):
                self.logger.warning(
                    "Recording verified experience without a valid benchmark"
                )
                measured_time = None
            outcome = (
                "improved"
                if improved and verified
                else "regressed" if verified and measured_time is not None
                else "success" if verified
                else "failed"
            )
            reflexion = result.get("reflexion") or {}
            if (reflexion.get("round_num") is not None
                    and reflexion["round_num"] != attempt.get("round_num")):
                self.logger.warning("Ignoring reflection from a different attempt round")
                reflexion = {}
            claims = normalize_claims(reflexion.get("claims"))
            lessons = reflexion.get("lessons") or []
            lesson = "; ".join(str(item) for item in lessons)
            if not lesson:
                lesson = str(reflexion.get("reasoning") or "")
            metrics = {
                "compute_sol_pct": attempt.get("compute_sol_pct", 0.0),
                "memory_sol_pct": attempt.get("memory_sol_pct", 0.0),
                "combined_sol_pct": attempt.get("combined_sol_pct", 0.0),
            }
            self.experience_store.add_online(
                ExperienceRecord(
                    signature=self._active_experience_signature,
                    direction=getattr(self, "_active_experience_direction", "unknown"),
                    platform=platform,
                    kernel_backend=kernel_backend,
                    outcome=outcome,
                    kernel_code=kernel_code,
                    verified=verified,
                    case_results=tuple(attempt.get("case_results") or ()),
                    case_measurements=tuple(attempt.get("case_measurements") or ()),
                    comparison=attempt.get("comparison") or {},
                    action=str(attempt.get("recommended_fix") or ""),
                    bottleneck=str(attempt.get("bottleneck_category") or ""),
                    lesson=lesson,
                    lesson_claims=tuple(claims),
                    incumbent_time_ms=attempt.get("time_before_ms"),
                    selected_by_worker=improved,
                    error_message=str(attempt.get("error_message") or ""),
                    baseline_time_ms=(
                        attempt.get("evidence_baseline_ms")
                        or attempt.get("time_before_ms")
                    ),
                    kernel_time_ms=measured_time,
                    kernel_samples_ms=tuple(attempt.get("kernel_samples_ms") or ()),
                    baseline_samples_ms=tuple(
                        attempt.get("baseline_samples_ms") or ()
                    ),
                    improvement_pct=attempt.get("improvement_pct"),
                    profiler_metrics=metrics,
                    config_changes={
                        str(key): str(value)
                        for key, value in (attempt.get("config_changes") or {}).items()
                    },
                    parent_ref=str(result.get("parent_id") or ""),
                    hardware=str(result.get("hardware") or ""),
                    environment={
                        **collect_environment(),
                        # M1.1: contract attribution block (same as agent.py).
                        **attach_to_environment(build_task_contract(
                            getattr(self, "_active_problem_description", "") or "",
                            getattr(self, "_active_reference_source", None),
                            # ``_record_experiences`` is also reachable without
                            # a preceding ``run_optimization`` (resumed and
                            # record-only paths), so never assume the attribute
                            # exists; "unknown" resolves to the legacy contract.
                            direction=getattr(
                                self, "_active_experience_direction", "unknown"
                            ),
                        )),
                        "model": result.get("openai_model", self.openai_model),
                        "gpu_architecture": result.get("architecture") or "",
                        "reference_source_kind": "optimization_problem_file",
                        "raw_reflection": reflexion,
                        "reference_source_digest": getattr(
                            self, "_active_reference_source_digest", ""
                        ),
                    },
                ),
                session_id=getattr(self, "_experience_session_id", uuid4().hex),
                test_suite_hash=getattr(self, "_experience_test_hash", ""),
            )

    def _record_measured_start(
        self, kernel_code: str, time_ms: float, action: str,
        *, parent_ref: str = "", hardware: str = "",
        samples_ms: list[float] | None = None,
        comparison: dict[str, Any] | None = None,
        baseline_samples_ms: list[float] | None = None,
        case_measurements: list[dict[str, Any]] | None = None,
    ) -> None:
        """Retain a valid starting point even if later rounds never improve it."""
        if self.experience_store is None:
            return
        self.experience_store.add_online(
            ExperienceRecord(
                signature=self._active_experience_signature,
                direction=self._active_experience_direction,
                platform=self.worker_kwargs.get("target_platform", "cuda"),
                kernel_backend=self.worker_kwargs.get("kernel_backend", "triton"),
                outcome="success", verified=True, kernel_code=kernel_code,
                action=action, kernel_time_ms=time_ms,
                kernel_samples_ms=tuple(samples_ms or ()),
                baseline_samples_ms=tuple(baseline_samples_ms or ()),
                comparison=comparison or {},
                case_results=tuple(getattr(getattr(self, "verifier", None), "last_case_results", ()) or ()),
                case_measurements=tuple(case_measurements if case_measurements is not None else
                    (getattr(getattr(self, "benchmarker", None), "last_case_measurements", ()) or ())),
                parent_ref=parent_ref, hardware=(
                    hardware or getattr(self, "_active_experience_hardware", "")
                ),
                environment={
                    **collect_environment(), "model": self.openai_model,
                    # M1.1: contract attribution block (same as agent.py).
                    **attach_to_environment(build_task_contract(
                        getattr(self, "_active_problem_description", "") or "",
                        getattr(self, "_active_reference_source", None),
                        direction=self._active_experience_direction,
                    )),
                    "reference_source_kind": "optimization_problem_file",
                    "hardware_source": getattr(
                        self, "_active_experience_hardware_source", "unknown"
                    ),
                    "reference_source_digest": getattr(
                        self, "_active_reference_source_digest", ""
                    ),
                },
            ),
            session_id=self._experience_session_id,
            test_suite_hash=self._experience_test_hash,
        )

    def _benchmark_initial_kernel_samples(
        self, initial_kernel: str, problem_file: Path
    ) -> list[float]:
        """Use a backend's repeated windows where available, else legacy timing."""
        benchmarker = getattr(self, "benchmarker", None)
        sample_fn = getattr(benchmarker, "benchmark_kernel_samples", None)
        raw = (sample_fn(initial_kernel, problem_file)
               if callable(sample_fn)
               else [benchmarker.benchmark_kernel(initial_kernel, problem_file)])
        from ..case_suite import measurement_is_covered, valid_samples
        rows = getattr(benchmarker, "last_case_measurements", [])
        results = getattr(getattr(self, "verifier", None), "last_case_results", [])
        if (rows or results) and not measurement_is_covered(rows, results):
            self.logger.warning("Ignoring timing: measured cases do not match the verified full suite")
            return []
        if not valid_samples(raw):
            return []
        return [float(value) for value in raw]

    def _run_workers(
        self,
        candidates: list[CandidateRequest],
        round_num: int,
        problem_file: Path,
        test_code: list[str],
        pytorch_baseline: float,
    ) -> list[WorkerOutcome]:
        """Spawn workers for each candidate and collect results."""
        # Profile each distinct parent kernel once and share the NCU/roofline
        # result across sibling workers.  This avoids repeating an expensive,
        # semaphore-serialized NCU run for every (bottleneck, model) fanout.
        self._populate_baseline_cache(candidates, problem_file, round_num)
        for cand in candidates:
            parent_id = cand["parent"].program_id
            cand["baseline_metrics"] = self._baseline_profile_cache.get(parent_id)

        results = self.worker_runner.run_workers(
            candidates=candidates,
            round_num=round_num,
            problem_file=problem_file,
            test_code=test_code,
            pytorch_baseline=pytorch_baseline,
            shared_history=self.shared_history[-self.history_size :],
            shared_reflexions=self.shared_reflexions[-self.history_size :],
        )
        collect_worker_feedback(results, self.shared_history, self.shared_reflexions, self.logger)

        return results

    def _populate_baseline_cache(
        self,
        candidates: list[CandidateRequest],
        problem_file: Path,
        round_num: int,
    ) -> None:
        """Profile each distinct parent kernel once and cache the result.

        The cache is keyed by ``parent.program_id`` and persists across
        rounds, so a beam member that survives multiple rounds is profiled
        at most once.  If the manager-level profiler or roofline analyzer
        is unavailable, this is a no-op and workers fall back to profiling
        their own baselines.
        """
        if self._mgr_profiler is None or self._mgr_roofline is None:
            return

        from zjlab_agent.diagnostics.signals.profile_selection import primary_metrics
        from zjlab_agent.diagnostics.roofline.result_record import cached_roofline_fields

        baseline_dir = self.log_dir / "baseline_profiles"
        baseline_dir.mkdir(parents=True, exist_ok=True)

        # Collect (program_id, kernel_code) for parents we haven't cached yet.
        # De-dup by program_id since many candidates share the same parent.
        unseen: dict[str, str] = {}
        for cand in candidates:
            parent = cand["parent"]
            pid = parent.program_id
            if pid not in self._baseline_profile_cache and pid not in unseen:
                unseen[pid] = parent.kernel_code

        for pid, kernel_code in unseen.items():
            try:
                kernel_file = baseline_dir / f"{pid}.py"
                from zjlab_agent.artifacts.source_files import write_kernel_source

                kernel_file = write_kernel_source(kernel_file, kernel_code, self.logger)

                profiler_results = self._mgr_profiler.profile_kernel(
                    kernel_file, problem_file, round_num
                )
                if profiler_results is None or not getattr(
                    profiler_results, "metrics", None
                ):
                    # A non-None sentinel tells the worker that the manager
                    # already attempted this exact baseline.  Without it, the
                    # worker profiles once during baseline setup and again in
                    # round 1, multiplying a slow MCU failure path.
                    self._baseline_profile_cache[pid] = {
                        "profile_failed": True,
                        "ncu_metrics": None,
                    }
                    self.logger.warning(
                        f"Baseline profile failed for parent {pid}; "
                        f"workers will use code/experience fallback analysis."
                    )
                    continue

                ncu_metrics = profiler_results.metrics
                flat_metrics = primary_metrics(ncu_metrics)
                roofline_result = self._mgr_roofline.analyze(ncu_metrics=flat_metrics)

                self._baseline_profile_cache[pid] = {
                    **cached_roofline_fields(roofline_result),
                    "roofline_result": roofline_result,
                    "ncu_metrics": ncu_metrics,
                }
                self.logger.info(
                    f"Baseline profiled for parent {pid}: "
                    f"{roofline_result.bottleneck}-bound, "
                    f"{roofline_result.efficiency_pct:.1f}% SOL"
                )
            except Exception as e:
                self._baseline_profile_cache[pid] = {
                    "profile_failed": True,
                    "ncu_metrics": None,
                }
                self.logger.warning(
                    f"Baseline profile errored for parent {pid}: {e}; "
                    f"workers will use code/experience fallback analysis."
                )
