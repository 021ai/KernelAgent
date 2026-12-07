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


"""Main optimization orchestration logic."""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import asdict
from zjlab_agent.diagnostics.signals.profile_selection import primary_metrics as _get_triton_kernel_metrics
from pathlib import Path
from typing import Any

from zjlab_agent.diagnostics.signals.bottleneck_results import BottleneckFocus, BottleneckResult
from zjlab_agent.diagnostics.roofline.ncu_roofline import RooflineAnalyzer
from zjlab_agent.diagnostics.roofline.result_record import cached_roofline_fields
from zjlab_agent.optimization.attempt_records import (
    OptimizationAttempt as OptimizationAttempt,
    Reflexion as Reflexion,
    fallback_reflexion,
    reflection_from_output,
    reflexion_for_verification_failure,
)
from zjlab_agent.optimization.triton_parameters import extract_triton_config as extract_triton_config
from zjlab_agent.prompts.manager import PromptManager
from zjlab_agent.verification.candidate_validation import VerificationWorker
from zjlab_agent.artifacts.source_files import write_kernel_source
from utils.providers.base import BaseProvider

from zjlab_agent.optimization.execution.candidate_selection import CandidateSelection, KernelMeasurement
from zjlab_agent.optimization.execution.round_candidate import request_candidate, verify_candidate
from zjlab_agent.optimization.execution.run_measurements import RunMeasurements


class OptimizationOrchestrator:
    """Orchestrates the main optimization loop."""

    def __init__(
        self,
        profiler: Any,
        benchmarker: Any,
        bottleneck_analyzer: Any,
        verification_worker: VerificationWorker,
        prompt_manager: PromptManager,
        provider: BaseProvider,
        model: str,
        high_reasoning_effort: bool,
        kernel_file: Path,
        gpu_specs: dict[str, Any] | None,
        pytorch_baseline_time: float | None,
        artifact_dir: Path,
        output_dir: Path,
        logger: logging.Logger,
        roofline_analyzer: RooflineAnalyzer,
        divergence_threshold: float = 50.0,
        sol_improvement_threshold: float = 5.0,
        bottleneck_id: int | None = None,
        bottleneck_override: str | None = None,
        # Shared history from beam search manager
        prior_history: list[dict] | None = None,
        prior_reflexions: list[dict] | None = None,
        rag_prescriber: Any | None = None,
        experience_context: str | None = None,
    ):
        """
        Initialize optimization orchestrator.

        Args:
            profiler: KernelProfiler instance
            benchmarker: Benchmark instance (handles both kernel and PyTorch benchmarking)
            bottleneck_analyzer: BottleneckAnalyzer instance
            verification_worker: VerificationWorker for verify + refine
            prompt_manager: PromptManager for building optimization prompts
            provider: LLM provider instance
            model: Model name for LLM calls
            high_reasoning_effort: Whether to use high reasoning effort
            kernel_file: Path to kernel file for writing
            gpu_specs: GPU specifications for optimization prompt
            pytorch_baseline_time: Pre-computed PyTorch baseline
            artifact_dir: Directory for optimization artifacts
            output_dir: Directory for final output (best_kernel.py)
            logger: Logger instance
            roofline_analyzer: RooflineAnalyzer for optimization guidance and early termination
            divergence_threshold: Max % worse performance before reverting to best kernel
            sol_improvement_threshold: Min SOL % improvement to accept kernel even if runtime doesn't improve
            bottleneck_id: Which bottleneck to use from LLM results (1-indexed, for beam search diversity)
            bottleneck_override: Pre-computed bottleneck category to skip LLM analysis
            rag_prescriber: Optional RAGPrescriber instance for retrieval-augmented optimization
        """
        # Components
        self.profiler = profiler
        self.benchmarker = benchmarker
        self.bottleneck_analyzer = bottleneck_analyzer
        self.verification_worker = verification_worker
        self.prompt_manager = prompt_manager

        # LLM configuration
        self.provider = provider
        self.model = model
        self.high_reasoning_effort = high_reasoning_effort

        # File configuration
        self.kernel_file = kernel_file

        # Configuration
        self.gpu_specs = gpu_specs
        self.pytorch_baseline_time = pytorch_baseline_time
        self.divergence_threshold = divergence_threshold
        self.sol_improvement_threshold = sol_improvement_threshold

        # Paths
        self.artifact_dir = artifact_dir
        self.output_dir = output_dir

        # Logger
        self.logger = logger

        # Optional roofline analyzer
        self.roofline_analyzer = roofline_analyzer

        # Optional RAG prescriber
        self.rag_prescriber = rag_prescriber
        self.experience_context = experience_context or ""

        # Bottleneck selection for beam search diversity (1-indexed)
        self.bottleneck_id = bottleneck_id

        # Pre-computed bottleneck override (skip LLM analysis if set)
        self.bottleneck_override = bottleneck_override

        self.attempt_history = deque(
            (OptimizationAttempt.from_dict(row) for row in prior_history or ()),
            maxlen=10,
        )
        self.reflexions = [Reflexion.from_dict(row) for row in prior_reflexions or ()]
        self.history_size = 5

    def optimize_kernel(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: list[str],
        known_kernel_time: float | None = None,
        max_opt_rounds: int = 5,
        baseline_metrics: dict[str, Any] | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """
        Main optimization loop.

        Args:
            kernel_code: Initial kernel code
            problem_file: Path to problem file
            test_code: List of test code strings (primary + additional tests)
            known_kernel_time: Known performance of kernel_code in ms
            max_opt_rounds: Maximum optimization rounds
            baseline_metrics: Optional pre-computed NCU profile + roofline result
                for ``kernel_code``. When supplied, the orchestrator skips its
                own NCU runs on the baseline (used when the manager shares a
                single profile across sibling workers in the same round).
                Expected keys: ``efficiency_pct``, ``compute_sol_pct``,
                ``memory_sol_pct``, ``bottleneck``, ``roofline_result``,
                ``ncu_metrics``.

        Returns:
            Tuple of (success, best_kernel_code, performance_metrics)
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting hardware-guided optimization")
        self.logger.info("=" * 80)
        self._last_attempt_kernel_code: str | None = None

        # Initialize state
        error_feedback = ""
        best_ncu_metrics: dict[str, Any] | None = None
        best_bottleneck_category: str | None = None
        best_round_num: int = 0
        early_stop_reason = ""
        any_verified = False
        self._profiling_unavailable = False

        # Cached baseline NCU — consumed at most once by _profile_and_analyze
        # when it runs on the identical baseline kernel (round 1 only).
        self._pending_baseline_metrics: dict[str, Any] | None = baseline_metrics

        # Reset roofline history for new optimization run
        self.roofline_analyzer.reset_history()

        # Note: We don't reset attempt_history and reflexions here because
        # they may contain prior history from beam search manager passed in __init__

        # Extract problem description
        problem_description = problem_file.read_text()
        self.logger.info(f"Problem: {problem_description[:100]}...")

        # Benchmark baseline and PyTorch (now includes baseline SOL profiling)
        best_time, baseline_results, pytorch_baseline_time, baseline_sol = (
            self._benchmark_baseline(
                kernel_code, problem_file, known_kernel_time, baseline_metrics
            )
        )

        selection = CandidateSelection.start(kernel_code, best_time, baseline_sol)
        best_runtime_ptx_hash: str | None = None

        # Optimization rounds
        for round_num in range(1, max_opt_rounds + 1):
            self.logger.info("")
            self.logger.info("=" * 80)
            self.logger.info(f"ROUND {round_num}/{max_opt_rounds}")
            self.logger.info("=" * 80)

            # Profile and analyze bottleneck
            bottleneck_results, roofline_result, ncu_metrics = (
                self._profile_and_analyze(selection.current, problem_file, round_num)
            )

            # Log roofline for the kernel we just profiled
            if ncu_metrics:
                flat_metrics = _get_triton_kernel_metrics(ncu_metrics)
                roofline_check = self.roofline_analyzer.analyze(
                    ncu_metrics=flat_metrics,
                )
                self.logger.info(
                    f"[{round_num}] Roofline (kernel_round_{round_num - 1}): "
                    f"{roofline_check.bottleneck}-bound, {roofline_check.efficiency_pct:.1f}% SOL "
                    f"(Compute: {roofline_check.compute_sol_pct:.1f}%, "
                    f"Memory: {roofline_check.memory_sol_pct:.1f}%)"
                )

            if not bottleneck_results:
                self.logger.warning(
                    f"[{round_num}] No analysis available, skipping round"
                )
                continue

            # Build optimization prompt using PromptManager with correct API
            # Select bottleneck based on bottleneck_id for beam search diversity
            if (
                self.bottleneck_id is not None
                and len(bottleneck_results) >= self.bottleneck_id
            ):
                primary = bottleneck_results[self.bottleneck_id - 1]  # 1-indexed
            else:
                primary = bottleneck_results[0]

            focus = BottleneckFocus.from_result(primary)

            # Get recent attempts for history (limit to history_size)
            recent_attempts = list(self.attempt_history)[-self.history_size :]

            # Create current attempt (will be completed after benchmarking)
            current_attempt = OptimizationAttempt(
                round_num=round_num,
                worker_id=0,
                bottleneck_category=focus.category,
                root_cause=focus.root_cause.get("cause", ""),
                recommended_fix=focus.recommended_fix.get("fix", ""),
                time_before_ms=selection.runtime.time_ms,
            )

            # Extract config from current kernel for tracking changes
            current_config = extract_triton_config(selection.current)

            # RAG retrieval
            rag_context = self.experience_context or None
            if self.rag_prescriber is not None:
                rag_query = f"{primary.category}: {primary.summary}"
                if primary.recommended_fixes:
                    rag_query += f" {focus.recommended_fix.get('fix', '')}"
                try:
                    opt_node, scores = self.rag_prescriber.retrieve(rag_query)
                    if opt_node is not None:
                        static_context = self.rag_prescriber.build_context(opt_node)
                        rag_context = (
                            f"{rag_context}\n\n{static_context}"
                            if rag_context
                            else static_context
                        )
                        self.logger.info(
                            f"[{round_num}] RAG retrieved pattern (len={len(rag_context)})"
                        )
                except Exception as e:
                    self.logger.warning(f"[{round_num}] RAG retrieval failed: {e}")

            opt_prompt = self.prompt_manager.render_kernel_optimization_prompt(
                problem_description=problem_description,
                kernel_code=selection.current,
                gpu_specs=self.gpu_specs,
                roofline=roofline_result.to_dict() if roofline_result else {},
                **focus.prompt_fields(),
                pytorch_baseline_ms=pytorch_baseline_time,
                current_best_ms=selection.runtime.time_ms,
                error_feedback=error_feedback if error_feedback else None,
                recent_attempts=recent_attempts if recent_attempts else None,
                reflexions=self.reflexions[-self.history_size :]
                if self.reflexions
                else None,
                rag_context=rag_context,
            )

            optimized_kernel = request_candidate(
                self.verification_worker, self.artifact_dir, self.logger, opt_prompt, round_num,
            )
            if not optimized_kernel:
                error_feedback = "Failed to extract valid kernel code. Please provide complete kernel wrapped in ```python blocks."
                continue
            self._last_attempt_kernel_code = optimized_kernel

            success, optimized_kernel, verify_error = verify_candidate(
                self.verification_worker, self.logger, round_num,
                optimized_kernel, test_code, problem_description,
            )
            if optimized_kernel:
                self._last_attempt_kernel_code = optimized_kernel
            current_attempt.case_results = getattr(self.verification_worker, "last_case_results", [])
            if not success:
                error_feedback = (
                    verify_error or "Previous attempt failed correctness check."
                )
                # Record failed attempt
                current_attempt.passed_verification = False
                current_attempt.error_message = error_feedback
                self.attempt_history.append(current_attempt)
                reflection = self._generate_reflexion(current_attempt)
                if reflection:
                    self.reflexions.append(reflection)
                continue

            # Verification may return a refined source; benchmark and persist
            # that exact source rather than the original proposal or best-so-far.
            self._last_attempt_kernel_code = optimized_kernel

            error_feedback = ""

            parent_bench, bench_results = self._benchmark_paired_candidate(
                selection.runtime.source, optimized_kernel, problem_file, round_num,
            )
            parent_samples = parent_bench.get("samples_ms", [])
            from zjlab_agent.case_suite import paired_cases
            current_attempt.case_measurements = paired_cases(parent_bench, bench_results)
            current_attempt.comparison = bench_results.get("comparison", {})
            if (len(parent_samples) >= 3 and all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > 0
                for value in parent_samples
            )):
                current_attempt.baseline_samples_ms = parent_samples
                current_attempt.evidence_baseline_ms = parent_bench["time_ms"]

            new_time = bench_results["time_ms"]
            current_attempt.kernel_samples_ms = bench_results.get("samples_ms", [])
            new_ptx_hash = bench_results.get("ptx_hash")
            self.logger.info(
                "[%s] Paired benchmark: parent=%s ms samples=%s; "
                "candidate=%s ms samples=%s",
                round_num,
                parent_bench.get("time_ms"),
                current_attempt.baseline_samples_ms,
                new_time,
                current_attempt.kernel_samples_ms,
            )

            # Profile the NEW kernel to get its SOL metrics
            if self._profiling_unavailable:
                self.logger.warning(
                    f"[{round_num}] Skipping candidate MCU profiling because "
                    "baseline PFM collection failed"
                )
                new_kernel_metrics = None
            else:
                new_kernel_metrics = self._profile_kernel_for_sol(
                    optimized_kernel, problem_file, round_num
                )
            new_sol = (
                new_kernel_metrics.get("efficiency_pct", 0.0)
                if new_kernel_metrics
                else 0.0
            )

            # Complete the attempt with benchmark results
            new_config = extract_triton_config(optimized_kernel)
            config_changes = {}
            for key in set(current_config.keys()) | set(new_config.keys()):
                old_val = current_config.get(key)
                new_val = new_config.get(key)
                if old_val != new_val:
                    config_changes[key] = f"{old_val}→{new_val}"

            improvement_pct = (
                ((selection.runtime.time_ms - new_time) / selection.runtime.time_ms * 100)
                if selection.runtime.time_ms > 0
                else 0
            )
            current_attempt.time_after_ms = new_time
            current_attempt.improvement_pct = improvement_pct
            current_attempt.is_improvement = bool(current_attempt.comparison.get("adopt")
                                                  and new_time < selection.runtime.time_ms)
            current_attempt.passed_verification = True
            any_verified = True
            current_attempt.config_changes = config_changes

            # Add SOL metrics from new kernel profiling
            if new_kernel_metrics:
                current_attempt.compute_sol_pct = new_kernel_metrics.get(
                    "compute_sol_pct", 0.0
                )
                current_attempt.memory_sol_pct = new_kernel_metrics.get(
                    "memory_sol_pct", 0.0
                )
                current_attempt.combined_sol_pct = new_sol

            # Add attempt to history
            self.attempt_history.append(current_attempt)

            # Generate reflexion for this attempt
            reflexion = self._generate_reflexion(current_attempt)
            if reflexion:
                self.reflexions.append(reflexion)

            selection = selection.consider(
                KernelMeasurement(optimized_kernel, new_time, new_sol),
                round_num=round_num,
                logger=self.logger,
                divergence_threshold=self.divergence_threshold,
                allow_runtime_improvement=current_attempt.is_improvement,
            )

            if selection.runtime.source == optimized_kernel or new_sol > selection.utilization.sol:
                best_round_num = round_num
                best_bottleneck_category = primary.category
                if new_kernel_metrics:
                    best_ncu_metrics = new_kernel_metrics.get("ncu_metrics")
            if selection.runtime.source == optimized_kernel:
                best_runtime_ptx_hash = new_ptx_hash

            # Roofline check for early termination
            # Use best_runtime kernel's SOL for early termination check
            # We want a kernel that is both fast AND efficient
            if new_kernel_metrics:
                roofline_check = new_kernel_metrics.get("roofline_result")
                if roofline_check:
                    self.logger.info(
                        f"[{round_num}] Roofline: {roofline_check.bottleneck}-bound, "
                        f"{roofline_check.efficiency_pct:.1f}% SOL "
                        f"(Compute: {roofline_check.compute_sol_pct:.1f}%, "
                        f"Memory: {roofline_check.memory_sol_pct:.1f}%)"
                    )

                    # Only early terminate if the best runtime kernel is at roofline
                    # This prevents stopping with a slow but "efficient" kernel
                    if (
                        selection.runtime.source == optimized_kernel
                        and roofline_check.at_roofline
                    ):
                        should_stop, stop_reason = self.roofline_analyzer.should_stop(
                            roofline_check
                        )
                        # ``should_stop`` is the platform abstraction.  Do not
                        # reach into an implementation-specific ``config``
                        # attribute: lazy platform adapters intentionally only
                        # expose the RooflineAnalyzerBase protocol.
                        if should_stop:
                            self.logger.info(
                                f"[{round_num}] 🎯 Early termination: {stop_reason}"
                            )
                            early_stop_reason = stop_reason
                            break

        # Profile the final best kernel to get its roofline
        if best_round_num > 0:
            final_dir = self.artifact_dir / f"final_best_round_{best_round_num}"
            final_dir.mkdir(parents=True, exist_ok=True)
            final_kernel_file = write_kernel_source(
                final_dir / "kernel.py", selection.runtime.source, self.logger,
            )
            if final_kernel_file.exists():
                self.logger.info(
                    f"Profiling final best kernel (round {best_round_num})..."
                )
                final_profiler_results = self.profiler.profile_kernel(
                    final_kernel_file, problem_file, best_round_num
                )
                if final_profiler_results and final_profiler_results.metrics:
                    best_ncu_metrics = final_profiler_results.metrics
                    final_flat_metrics = _get_triton_kernel_metrics(best_ncu_metrics)
                    final_roofline = self.roofline_analyzer.analyze(
                        ncu_metrics=final_flat_metrics,
                    )
                    self.logger.info(
                        f"Final roofline (kernel_round_{best_round_num}): "
                        f"{final_roofline.bottleneck}-bound, {final_roofline.efficiency_pct:.1f}% SOL "
                        f"(Compute: {final_roofline.compute_sol_pct:.1f}%, "
                        f"Memory: {final_roofline.memory_sol_pct:.1f}%)"
                    )

        # Final results - use best runtime kernel as primary result
        measurements = RunMeasurements(
            selection.runtime, selection.utilization,
            baseline_results["time_ms"], pytorch_baseline_time,
        )
        return self._finalize_results(
            measurements,
            rounds=max_opt_rounds,
            ncu_metrics=best_ncu_metrics,
            bottleneck_category=best_bottleneck_category,
            early_stop_reason=early_stop_reason,
            any_verified=any_verified,
            best_runtime_ptx_hash=best_runtime_ptx_hash,
        )

    def _benchmark_paired_candidate(
        self, parent_code: str, candidate_code: str,
        problem_file: Path, round_num: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Measure the parent and candidate without overwriting native bundles."""
        parent_dir = self.artifact_dir / f"paired_round_{round_num}" / "parent"
        parent_dir.mkdir(parents=True, exist_ok=True)
        parent_file = write_kernel_source(
            parent_dir / "kernel.py", parent_code, self.logger,
        )
        candidate_file = write_kernel_source(
            self.artifact_dir / f"kernel_round_{round_num}.py",
            candidate_code, self.logger,
        )
        pair_fn = getattr(self.benchmarker, "benchmark_pair", None)
        if callable(pair_fn):
            parent_result, candidate_result = pair_fn(parent_file, candidate_file, problem_file)
        else:
            parent_result = self.benchmarker.benchmark_kernel(parent_file, problem_file)
            candidate_result = self.benchmarker.benchmark_kernel(candidate_file, problem_file)
            from zjlab_agent.measurement_policy import compare
            candidate_result["comparison"] = compare(parent_result.get("samples_ms", []),
                                                       candidate_result.get("samples_ms", []))
        from zjlab_agent.case_suite import measurement_is_covered, paired_cases
        cases = candidate_result.get("case_measurements", [])
        checked = getattr(getattr(self, "verification_worker", None), "last_case_results", [])
        if (cases or checked) and (not measurement_is_covered(cases, checked)
                or any(not row["benchmark"]["paired"] for row in paired_cases(parent_result, candidate_result))
                or len(parent_result.get("case_measurements", [])) != len(cases)):
            self.logger.warning("Rejecting suite score: correctness coverage or parent case pairing differs")
            candidate_result = {**candidate_result, "time_ms": float("inf"), "samples_ms": []}
            candidate_result["comparison"] = {**candidate_result.get("comparison", {}),
                                              "adopt": False, "reason": "verification_coverage_mismatch"}
        self.logger.info("Noise-aware comparison: %s", candidate_result.get("comparison"))
        return parent_result, candidate_result

    def _benchmark_baseline(
        self,
        kernel_code: str,
        problem_file: Path,
        known_kernel_time: float | None,
        cached_baseline_metrics: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, float], float | None, float]:
        """Benchmark baseline kernel and PyTorch, and profile baseline SOL.

        When ``cached_baseline_metrics`` is supplied, the NCU/roofline step
        is skipped and the cached values are reused — this lets the manager
        share a single baseline profile across sibling workers operating on
        the same parent kernel.

        Returns:
            Tuple of (best_time, baseline_results, pytorch_baseline_time, baseline_sol)
        """
        baseline = self._measure_initial_kernel(kernel_code, problem_file, known_kernel_time)
        baseline_time = baseline["time_ms"]
        baseline_sol = self._resolve_baseline_sol(kernel_code, problem_file, cached_baseline_metrics)
        pytorch_time = self._measure_pytorch_reference(problem_file)
        return baseline_time, baseline, pytorch_time, baseline_sol

    def _measure_initial_kernel(
        self, kernel_code: str, problem_file: Path, known_time_ms: float | None
    ) -> dict[str, float]:
        initial_path = self.artifact_dir / "kernel_round_0.py"
        if known_time_ms and known_time_ms != float("inf"):
            self.logger.info(f"📊 Using known kernel time: {known_time_ms:.4f} ms")
            write_kernel_source(initial_path, kernel_code, self.logger)
            return {"time_ms": known_time_ms, "speedup": 1.0}

        write_kernel_source(self.kernel_file, kernel_code, self.logger)
        kernel = write_kernel_source(initial_path, kernel_code, self.logger)
        result = self.benchmarker.benchmark_kernel(kernel, problem_file)
        self.logger.info(f"📊 Baseline time: {result['time_ms']:.4f} ms")
        return result

    def _resolve_baseline_sol(
        self, kernel_code: str, problem_file: Path, cached: dict[str, Any] | None
    ) -> float:
        if cached is None:
            metrics = self._profile_kernel_for_sol(kernel_code, problem_file, 0)
        elif cached.get("profile_failed"):
            self.logger.warning("📊 Baseline SOL unavailable: manager MCU PFM collection failed")
            return 0.0
        else:
            self.logger.info("📊 Baseline SOL: (using cached profile from manager)")
            metrics = cached

        if not metrics:
            return 0.0
        sol = metrics.get("efficiency_pct", 0.0)
        self.logger.info(
            f"📊 Baseline SOL: {sol:.1f}% ({metrics.get('bottleneck', 'unknown')}-bound, "
            f"Compute: {metrics.get('compute_sol_pct', 0.0):.1f}%, "
            f"Memory: {metrics.get('memory_sol_pct', 0.0):.1f}%)"
        )
        return sol

    def _measure_pytorch_reference(self, problem_file: Path) -> float | None:
        time = self.pytorch_baseline_time
        suffix = " (pre-computed)"
        if time is None:
            time = self.benchmarker.benchmark_pytorch(problem_file).get("time_ms", float("inf"))
            suffix = ""
        if time == float("inf"):
            return None
        self.logger.info(f"📊 PyTorch baseline: {time:.4f} ms{suffix}")
        return time

    def _profile_and_analyze(
        self,
        current_kernel: str,
        problem_file: Path,
        round_num: int,
    ) -> tuple[list[BottleneckResult] | None, Any | None, dict[str, Any] | None]:
        """Profile kernel and analyze bottlenecks.

        Returns:
            Tuple of (bottleneck_results, roofline_result, ncu_metrics).
            All can be None if profiling fails.
        """
        # If the manager pre-profiled the baseline for us, consume it in round 1
        # (when current_kernel is still the baseline) and skip the NCU run.
        cached = self._pending_baseline_metrics
        if cached is not None and round_num == 1:
            if cached.get("ncu_metrics"):
                self.logger.info(
                    f"[{round_num}] Using cached baseline NCU profile (skipping NCU)"
                )
                # Still write the kernel file so downstream artifact paths are stable.
                kernel_file_round = write_kernel_source(
                    self.artifact_dir / f"kernel_round_{round_num - 1}.py",
                    current_kernel,
                    self.logger,
                )
                ncu_metrics = cached["ncu_metrics"]
                self._pending_baseline_metrics = None  # consume once
            elif cached.get("profile_failed"):
                self.logger.warning(
                    f"[{round_num}] Manager MCU profiling already failed; "
                    "skipping duplicate profiling and using code/experience analysis"
                )
                self._pending_baseline_metrics = None
                self._profiling_unavailable = True
                bottleneck_results = self.bottleneck_analyzer.analyze(
                    current_kernel, {}, round_num, None
                )
                return bottleneck_results or None, None, None
            else:
                ncu_metrics = {}
        else:
            self.logger.info(f"[{round_num}] Profiling current kernel with NCU...")
            profiler_results = self._profile_source(
                current_kernel, problem_file, round_num, f"kernel_round_{round_num - 1}.py",
            )

            if profiler_results is None:
                self.logger.warning(
                    f"[{round_num}] Profiling failed; using code/experience analysis"
                )
                self._profiling_unavailable = True
                bottleneck_results = self.bottleneck_analyzer.analyze(
                    current_kernel, {}, round_num, None
                )
                return bottleneck_results or None, None, None

            ncu_metrics = profiler_results.metrics

            if not ncu_metrics:
                return None, None, ncu_metrics

        # Run roofline analysis
        flat_metrics = _get_triton_kernel_metrics(ncu_metrics, prefer_generated=False) if ncu_metrics else {}
        roofline_result = self.bottleneck_analyzer.roofline.analyze(flat_metrics)

        # Use pre-computed bottleneck if override is set
        if self.bottleneck_override:
            self.logger.info(
                f"[{round_num}] Using pre-computed bottleneck: {self.bottleneck_override}-bound (with LLM analysis for details)"
            )
            # Call LLM to get diverse root_causes and recommended_fixes
            llm_results = self.bottleneck_analyzer.analyze(
                current_kernel, ncu_metrics, round_num, roofline_result
            )

            if llm_results:
                # Create results with pre-computed category but LLM-generated details
                # This preserves diversity across workers (different bottleneck_id = different root causes)
                bottleneck_results = [
                    BottleneckResult(
                        category=self.bottleneck_override,  # Override with pre-computed
                        summary=f"Pre-computed: {self.bottleneck_override}-bound kernel",
                        reasoning=r.reasoning,
                        root_causes=r.root_causes,
                        recommended_fixes=r.recommended_fixes,
                    )
                    for r in llm_results
                ]
            else:
                self.logger.warning(
                    f"[{round_num}] LLM analysis failed, using empty root_causes/fixes"
                )
                bottleneck_results = [
                    BottleneckResult(
                        category=self.bottleneck_override,
                        summary=f"Pre-computed: {self.bottleneck_override}-bound kernel",
                        reasoning="Classification based on operation arithmetic intensity",
                        root_causes=[],
                        recommended_fixes=[],
                    )
                ]
        else:
            # Run bottleneck analysis via LLM
            self.logger.info(f"[{round_num}] Analyzing bottleneck...")
            bottleneck_results = self.bottleneck_analyzer.analyze(
                current_kernel, ncu_metrics, round_num, roofline_result
            )

        if bottleneck_results:
            strategy_file = self.artifact_dir / f"round{round_num:03d}_strategy.json"
            with open(strategy_file, "w") as f:
                json.dump([r.to_dict() for r in bottleneck_results], f, indent=2)
            return bottleneck_results, roofline_result, ncu_metrics

        return None, roofline_result, ncu_metrics

    def _profile_source(
        self, source: str, problem_file: Path, round_num: int, artifact_name: str
    ) -> Any | None:
        kernel_file = write_kernel_source(self.artifact_dir / artifact_name, source, self.logger)
        return self.profiler.profile_kernel(kernel_file, problem_file, round_num)

    def _profile_kernel_for_sol(
        self,
        kernel_code: str,
        problem_file: Path,
        round_num: int,
    ) -> dict[str, Any] | None:
        """Profile a kernel to get its SOL metrics.

        This is a lightweight profiling specifically for SOL measurement,
        used to evaluate the new kernel after benchmarking.

        Args:
            kernel_code: Kernel code to profile
            problem_file: Path to problem file
            round_num: Current round number

        Returns:
            Dict with efficiency_pct, roofline_result, ncu_metrics, or None if profiling fails
        """
        try:
            report = self._profile_source(
                kernel_code, problem_file, round_num, f"kernel_round_{round_num}_sol.py",
            )
            if report is None or not report.metrics:
                return None
            metrics = report.metrics
            roofline = self.roofline_analyzer.analyze(
                ncu_metrics=_get_triton_kernel_metrics(metrics),
            )
            return {
                **cached_roofline_fields(roofline),
                "roofline_result": roofline,
                "ncu_metrics": metrics,
            }

        except Exception as e:
            self.logger.warning(f"[{round_num}] SOL profiling failed: {e}")
            return None

    def _generate_reflexion(self, attempt: OptimizationAttempt) -> Reflexion | None:
        """
        Generate a reflexion for an optimization attempt using LLM.

        Args:
            attempt: The completed optimization attempt to reflect on

        Returns:
            Reflexion object, or None if generation fails
        """
        if not attempt.passed_verification:
            return reflexion_for_verification_failure(attempt)

        try:
            response = self.provider.get_response(
                self.model,
                [{"role": "user", "content": self.prompt_manager.render_reflexion_prompt(attempt)}],
                max_tokens=2048,
            )
            text = response.content
            artifact = self.artifact_dir / f"round{attempt.round_num:03d}_reflexion.txt"
            artifact.write_text(text)
            return self._parse_reflexion_response(text, attempt)

        except Exception as e:
            self.logger.warning(
                f"[{attempt.round_num}] Failed to generate reflexion: {e}"
            )
            return fallback_reflexion(attempt, error=type(e).__name__)

    def _parse_reflexion_response(
        self, response_text: str, attempt: OptimizationAttempt
    ) -> Reflexion:
        """Parse LLM response into Reflexion object."""
        reflection = reflection_from_output(response_text, attempt)
        if reflection is not None:
            return reflection
        return fallback_reflexion(
            attempt,
            reasoning=f"Applied {attempt.recommended_fix}. Performance changed by {attempt.improvement_pct:+.1f}%",
        )

    def _update_kernels(
        self,
        optimized_kernel: str,
        new_time: float,
        new_sol: float,
        current_kernel: str,
        best_runtime_kernel: str,
        best_runtime_time: float,
        best_runtime_sol: float,
        best_sol_kernel: str,
        best_sol_time: float,
        best_sol_sol: float,
        round_num: int,
        allow_runtime_improvement: bool | None = None,
    ) -> tuple[str, str, float, float, str, float, float]:
        """Update current and best kernels based on performance and SOL.

        Uses two-kernel tracking to avoid mixing metrics from different kernels:
        - best_runtime_kernel: The kernel with the best runtime (primary result)
        - best_sol_kernel: The kernel with the best SOL (for analysis)

        Returns:
            Tuple of (current_kernel,
                      best_runtime_kernel, best_runtime_time, best_runtime_sol,
                      best_sol_kernel, best_sol_time, best_sol_sol)
        """
        selection = CandidateSelection(
            current_kernel,
            KernelMeasurement(best_runtime_kernel, best_runtime_time, best_runtime_sol),
            KernelMeasurement(best_sol_kernel, best_sol_time, best_sol_sol),
        ).consider(
            KernelMeasurement(optimized_kernel, new_time, new_sol),
            round_num=round_num,
            logger=self.logger,
            divergence_threshold=self.divergence_threshold,
            allow_runtime_improvement=allow_runtime_improvement,
        )
        return (
            selection.current, selection.runtime.source, selection.runtime.time_ms,
            selection.runtime.sol, selection.utilization.source, selection.utilization.time_ms,
            selection.utilization.sol,
        )

    def _finalize_results(
        self,
        measurements: RunMeasurements,
        *,
        rounds: int,
        ncu_metrics: dict[str, Any] | None = None,
        bottleneck_category: str | None = None,
        early_stop_reason: str = "",
        any_verified: bool = False,
        best_runtime_ptx_hash: str | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Publish the runtime winner and attach measurement and history evidence."""
        for message in measurements.messages(early_stop_reason):
            self.logger.info(message)
        winner = measurements.runtime
        write_kernel_source(self.output_dir / "best_kernel.py", winner.source, self.logger)
        perf_metrics = measurements.metrics(rounds=rounds, ptx_hash=best_runtime_ptx_hash)

        if bottleneck_category:
            perf_metrics["bottleneck_addressed"] = bottleneck_category
            perf_metrics["bottleneck_category"] = bottleneck_category

        # Add NCU metrics if available
        if ncu_metrics:
            kernel_metrics = next(iter(ncu_metrics.values()), {})
            perf_metrics["memory_throughput"] = kernel_metrics.get(
                "dram__throughput.avg.pct_of_peak_sustained_elapsed"
            )
            perf_metrics["compute_throughput"] = kernel_metrics.get(
                "sm__throughput.avg.pct_of_peak_sustained_elapsed"
            )

        if early_stop_reason:
            perf_metrics["early_stop_reason"] = early_stop_reason

        if self.gpu_specs:
            perf_metrics["hardware"] = str(self.gpu_specs.get("name") or "")
            perf_metrics["architecture"] = str(
                self.gpu_specs.get("architecture") or ""
            )

        # Include last attempt and reflexion for shared history (beam search)
        if self.attempt_history and self._last_attempt_kernel_code:
            perf_metrics["last_attempt"] = asdict(self.attempt_history[-1])
            perf_metrics["last_attempt_kernel_code"] = self._last_attempt_kernel_code
        if (self.reflexions and self.attempt_history and
                self.reflexions[-1].round_num == self.attempt_history[-1].round_num):
            perf_metrics["last_reflexion"] = asdict(self.reflexions[-1])

        success = winner.time_ms != float("inf") and any_verified
        return success, winner.source, perf_metrics
