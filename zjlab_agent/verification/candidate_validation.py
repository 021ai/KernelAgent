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

"""Verification Worker for testing and refining individual kernels."""

import ast
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from zjlab_agent.targets.devices import get_platform
from zjlab_agent.artifacts.files import write_json_snapshot
from zjlab_agent.artifacts.run_logging import run_logger
from zjlab_agent.targets.backends import (
    KernelBundle,
    collect_template_instantiation_arities,
    extract_kernel_bundle,
    get_kernel_backend,
    validate_template_instantiations,
)
from zjlab_agent.prompts.context import format_test_code_for_llm
from utils.providers import get_model_provider
from utils.providers.base import resolve_output_cap

from ..artifacts.native_validation import require_musa_wrapper
from ..llm_output.code_blocks import select_code_block
from zjlab_agent.prompts.manager import PromptManager
from ..test_validation import validate_test_autograd, validate_test_layout, validate_kernel_globals
from .compute_policy import find_pytorch_fallback
from .refinement_feedback import RefinementFeedback
from .test_process import run_test_scripts
from .workspace import ensure_case_suite_import as ensure_case_suite_import
from .workspace import normalize_musa_imports as normalize_musa_imports
from .workspace import write_candidate, write_tests


# ---------------- Fix 6-1: output-cap truncation continuation ----------------
#
# The detector/continuation constants live in .llm_truncation so the agent seed
# path can reuse them (previously only the worker knew about truncation, so a
# seed cut at the cap was "repaired" by full regeneration under the same cap).
from ..llm_truncation import (  # noqa: E402  (import after the pattern tables)
    LLMCallResult,
    MAX_CONTINUATIONS,
    TRUNCATION_MARGIN_TOKENS,
    continuation_turn,
    request_completion,
    looks_truncated as _looks_truncated,
)


# ---------------- Fix P1 (B): classify malformed responses for next-round backstop ---
#
# A malformed response is a failed *attempt*, not a fatal error (fix P1 B): it
# should consume one round and be retried, not terminate the whole run. But the
# recovery prompt must match what a kernel-understanding model can actually act
# on. We split the malformed reasons three ways:
#   ① content  : nothing usable was produced -> regenerate fresh (no format nudge).
#   ② format   : code exists but the FILE-block structure is wrong -> re-state the
#                format contract in the model's own instruction vocabulary (the raw
#                "missing required files: ..." diagnostic is a validation-side
#                symptom the model was never trained to interpret).
#   ③ semantic : operator/contract defect (toolchain, device builtins, ...) -> feed
#                the reason directly; it is in the model's comprehension domain.
_MALFORMED_RESPONSE = "Malformed LLM kernel response"

_MALFORMED_CONTENT_MARKERS = (
    "no Python kernel code was extracted",
    "invalid Python syntax",
)
_MALFORMED_FORMAT_MARKERS = (
    "missing required files",
    "missing required top-level kernel_function",
    "kernel.py is missing required kernel_function",
)

_FORMAT_NUDGE = (
    "Repair only the complete bundle output format. "
    "Return all four files with literal FILE: kernel.py, FILE: binding.cpp, "
    "FILE: kernel.mu and FILE: setup.py headers immediately before fenced code. "
    "No prose, reference Model, input factories or test code in kernel.py. "
    "Preserve the public contract and do not weaken any test."
)

# Refine-time binding audit probe. Runs fully on CPU inside the workdir:
# extracts kernel_function's signature from kernel.py by AST (the def is
# exec'd but its body is never executed, so the audit works even when the
# extension did not build), builds the reference Model from the problem
# description the same way the case suite does (real source file +
# sys.modules registration, so getsource -- and therefore the
# decoy-parameter guard -- sees the same usage evidence as the authoritative
# gate), and prints what bind_kernel_call delivers per parameter.
BINDING_AUDIT_PROBE = r'''
import ast, re, sys, types
import torch
from kernel_call_binding import binding_audit

problem_description = sys.stdin.read()
headings = list(re.finditer(r"(?m)^## Describe2[^\n]*\n", problem_description))
source = problem_description[headings[-1].end():] if headings else problem_description
# Mirror the case-suite companion: a real file plus a sys.modules entry makes
# inspect.getsource work on the exec'd Model, so the decoy-parameter guard
# and the audit agree with the binding the verification gate actually
# performed.
open("case_reference.py", "w", encoding="utf-8").write(source)
problem = types.ModuleType("case_reference")
problem.__file__ = "case_reference.py"
sys.modules["case_reference"] = problem
exec(compile(source, "case_reference.py", "exec"), problem.__dict__)
get_init_inputs = getattr(problem, "get_init_inputs", lambda: [])
model = problem.Model(*get_init_inputs())
inputs = list(problem.get_inputs()) if callable(getattr(problem, "get_inputs", None)) else []

kernel_source = open("kernel.py", encoding="utf-8").read()
tree = ast.parse(kernel_source)
func = next((node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == "kernel_function"), None)
if func is None:
    sys.exit(0)
scope = {"__builtins__": __builtins__}
exec(compile(ast.Module(body=[func], type_ignores=[]), "<audit_kernel>", "exec"), scope)
print("BINDING_AUDIT_BEGIN")
print(binding_audit(scope["kernel_function"], model, inputs))
print("BINDING_AUDIT_END")
'''


def _classify_malformed(reason: str) -> str:
    """Return 'content' | 'format' | 'semantic' for a malformed-reason string."""
    if any(m in reason for m in _MALFORMED_CONTENT_MARKERS):
        return "content"
    if any(m in reason for m in _MALFORMED_FORMAT_MARKERS):
        return "format"
    return "semantic"


class VerificationWorker:
    """Worker that verifies and refines a single kernel implementation."""

    def __init__(
        self,
        worker_id: int,
        workdir: Path,
        log_dir: Path,
        max_rounds: int = 10,
        history_size: int = 8,
        openai_api_key: str | None = None,
        openai_model: str = "gpt-5",
        high_reasoning_effort: bool = True,
        target_platform: str = "cuda",
        no_cusolver: bool = False,
        test_timeout_s: int = 30,
        kernel_backend: str = "triton",
    ):
        """
        Initialize a verification worker.

        Args:
            worker_id: Unique identifier for this worker
            workdir: Working directory for this worker
            log_dir: Directory for logging
            max_rounds: Maximum refinement rounds
            history_size: Number of recent rounds to keep
            openai_api_key: OpenAI API key for refinement
            openai_model: Model name for refinement
            high_reasoning_effort: Whether to use high reasoning effort for OpenAI models
            target_platform: Target platform default: cuda
            no_cusolver: If True, disables cuSolver library usage
            test_timeout_s: Timeout in seconds for test execution
        """
        self.worker_id = worker_id
        self.workdir = Path(workdir)
        self.log_dir = Path(log_dir)
        self.max_rounds = max_rounds
        self.history_size = history_size
        self.openai_model = openai_model
        self.high_reasoning_effort = high_reasoning_effort
        self._platform_config = get_platform(target_platform)
        self.no_cusolver = no_cusolver
        self.test_timeout_s = test_timeout_s
        self._kernel_backend = get_kernel_backend(kernel_backend)
        # A2: last seen explicit-instantiation arities per (file, template name),
        # refreshed every round so an arity that drifts between repair rounds
        # (p77: 16 -> 18) is named explicitly in the rejection message.
        self._inst_arities: dict[tuple[str, str], tuple[int, ...]] = {}

        # Setup files
        self.kernel_file = self.workdir / "kernel.py"
        self.test_files: list[Path] = []

        # History for LLM context
        self.history = deque(maxlen=history_size)

        # Setup logging early so it is available for any error paths
        self._setup_logging()

        # Initialize prompt manager with resolved config
        self.prompt_manager = PromptManager(
            target_platform=self._platform_config,
            kernel_backend=self._kernel_backend,
        )

        # Initialize provider (may be unavailable in offline/test environments)
        self.provider = None
        try:
            self.provider = get_model_provider(self.openai_model)
        except ValueError as e:
            # Provider not available, will use mock mode
            self.logger.warning(f"Provider not available: {e}")

        # Fix 6-1: resolve the model's actual output cap once so the
        # truncation threshold and requested max_tokens track a model swap
        # instead of a hardcoded 16000/20000 pair.
        self.output_cap = resolve_output_cap(self.openai_model, self.provider)
        self._truncation_threshold = self.output_cap - TRUNCATION_MARGIN_TOKENS
        self.logger.info(
            "Output cap resolved for %s: %d (truncation threshold %d; set "
            "KERNELAGENT_OUTPUT_CAP or extend the provider registry if the "
            "model supports more)",
            self.openai_model,
            self.output_cap,
            self._truncation_threshold,
        )

        # Fix P1 (F): whole-run wall-clock budget. Once a malformed response no
        # longer terminates the run (fix P1 B), every round can legitimately be
        # consumed, so the round cap alone can no longer bound wall time. This
        # is the explicit backstop; 0 disables it.
        self.round_budget_s = int(os.getenv("KERNELAGENT_ROUND_BUDGET_S", "10800"))

    def _setup_logging(self) -> None:
        name = f"worker_{self.worker_id}"
        self.logger = run_logger(name, self.log_dir / f"{name}.log")

    def _extract_code_from_response(
        self,
        response_text: str,
        language: str = "python",
        prefer_kernel_function: bool = False,
    ) -> str | None:
        return select_code_block(
            response_text,
            language,
            prefer_kernel_function=prefer_kernel_function,
            logger=getattr(self, "logger", None),
        )

    def _validate_kernel_candidate(
        self, kernel_code: str | KernelBundle | None
    ) -> str | None:
        """Return a reason when extracted kernel code is structurally malformed."""
        if isinstance(kernel_code, str) and self._kernel_backend.name == "musa":
            kernel_code = extract_kernel_bundle(kernel_code)
        if isinstance(kernel_code, KernelBundle):
            try:
                require_musa_wrapper(kernel_code, self._kernel_backend)
                for name, source in kernel_code.files.items():
                    if name.endswith(".py"):
                        validate_kernel_globals(source)
            except (ValueError, SyntaxError) as exc:
                return str(exc)
            return None
        if not kernel_code or not kernel_code.strip():
            return "no Python kernel code was extracted from the model response"

        try:
            module = ast.parse(kernel_code)
        except SyntaxError as exc:
            line = f"line {exc.lineno}" if exc.lineno else "unknown line"
            return f"invalid Python syntax ({line}: {exc.msg})"

        has_kernel_function = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "kernel_function"
            for node in module.body
        )
        if not has_kernel_function:
            return "missing required top-level kernel_function definition"

        try:
            validate_kernel_globals(kernel_code)
        except ValueError as exc:
            return str(exc)

        return None

    def _test_validation_error(self, tests: list[str]) -> str | None:
        if self._kernel_backend.name != "musa":
            return None
        for index, source in enumerate(tests):
            try:
                validate_test_autograd(source)
                validate_test_layout(source)
            except ValueError as exc:
                return f"Invalid correctness test [{index}]; kernel refinement skipped: {exc}"
        return None

    def _write_kernel(self, kernel_code: str | KernelBundle):
        """Write only the kernel code to file."""
        write_candidate(
            self.kernel_file, kernel_code, native=self._kernel_backend.name == "musa"
        )
        self.logger.info("Updated kernel file")

    def _write_files(self, kernel_code: str | KernelBundle, test_code: list[str]):
        """Write kernel and test code to files.

        Note: The test code should import the kernel function from the kernel file:
            from kernel import kernel_function

        Both files are written to the same directory (workdir).

        Args:
            kernel_code: The kernel source code.
            test_code: List of test code strings. ``test_code[0]`` is the
                primary test written to ``test_kernel.py``; any subsequent
                entries are written to ``test_extra_{i}_kernel.py``.
        """
        self._write_kernel(kernel_code)
        self.test_files = write_tests(
            self.workdir, test_code, native=self._kernel_backend.name == "musa"
        )
        self.logger.info("Wrote kernel and %d test file(s)", len(self.test_files))

    def _detect_pytorch_compute(self, kernel_code: str | KernelBundle) -> str | None:
        """Detect disallowed PyTorch usage inside the kernel wrapper."""
        if isinstance(kernel_code, str) and self._kernel_backend.name == "musa":
            parsed = extract_kernel_bundle(kernel_code)
            if parsed is not None:
                kernel_code = parsed
        source = (
            kernel_code.files.get("kernel.py", "")
            if isinstance(kernel_code, KernelBundle)
            else kernel_code
        )
        return find_pytorch_fallback(source, native_musa=self._kernel_backend.name == "musa")

    @staticmethod
    def _failure_diagnostic(result: subprocess.CompletedProcess) -> str:
        """Return the most actionable fragment of a failed test's real output.

        When a suite companion test crashes before emitting its ``RESULT_PREFIX``
        line (or emits no usable rows), the underlying process error (e.g. an
        ImportError, ModuleNotFoundError, or a compiler traceback) is far more
        actionable than a fixed placeholder string. Prefer the tail of stderr
        (which carries Python/toolchain tracebacks), falling back to stdout, and
        keep the fragment bounded so it fits into the refinement prompt.
        """
        fragment = (result.stderr or "").strip()
        if not fragment:
            fragment = (result.stdout or "").strip()
        if not fragment:
            return ""
        return fragment[-2000:]

    def _reference_requires_chunking(self) -> bool:
        """True when the explicit case suite had to evaluate its reference in chunks.

        Chunking only happens when the reference output exceeds the MUSA int32 element
        limit (2**31); a full-shape reference there silently returns zeros, so a
        generated test comparing against a full-shape reference cannot be authoritative.
        """
        return any(row.get("reference_chunked") for row in self.last_case_results)

    @staticmethod
    def _binding_audit_wanted(stdout: str, stderr: str, case_results: list) -> bool:
        """Numeric/bind failures only: the audit is noise after build errors.

        Explicit-case rows exist exactly when the kernel ran and produced
        numbers; a bind failure surfaces either as a failed row or as the
        binder's own message. Ninja/mcc build failures match neither.
        """
        if any(row.get("status") != "passed" for row in case_results or []):
            return True
        return "Cannot bind required kernel parameter" in (stdout + stderr)

    def _binding_audit_report(self, problem_description: str) -> str:
        """Run the CPU binding-audit probe in the workdir; '' when unavailable.

        Bounded and best-effort: a probe crash, timeout, or missing markers
        yields an empty report, and the refinement round proceeds exactly as
        before -- the audit augments feedback, it is never a gate.
        """
        probe = self.workdir / "binding_audit_probe.py"
        try:
            probe.write_text(BINDING_AUDIT_PROBE, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(probe)],
                cwd=str(self.workdir),
                input=problem_description,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        out = result.stdout or ""
        if "BINDING_AUDIT_BEGIN" not in out or "BINDING_AUDIT_END" not in out:
            return ""
        report = out.split("BINDING_AUDIT_BEGIN", 1)[1]
        report = report.split("BINDING_AUDIT_END", 1)[0].strip()
        return report[:2000]

    def _run_test(self) -> tuple[bool, str, str]:
        """
        Run the explicit companion first, then remaining scripts sequentially.

        Returns:
            Tuple of (success, stdout, stderr)
        """
        self.last_case_results = []
        try:
            if self._kernel_backend.name == "musa":
                build = subprocess.run(
                    [sys.executable, "setup.py", "build_ext", "--inplace"],
                    cwd=str(self.workdir),
                    capture_output=True,
                    text=True,
                    timeout=self.test_timeout_s,
                )
                if build.returncode != 0:
                    build_diagnostics = "\n".join(
                        part for part in (build.stdout, build.stderr) if part
                    )
                    self.logger.error(
                        "Native MUSA extension build failed. Exit code: %s, diagnostics: %s",
                        build.returncode,
                        build_diagnostics[-12000:],
                    )
                    return False, build.stdout, build_diagnostics
                self.logger.info("Native MUSA extension build passed")

            for test_file in self.test_files:
                if not test_file.exists():
                    return False, "", f"Required test file missing: {test_file.name}"
                command = [sys.executable, str(test_file)]
                if self._kernel_backend.name == "musa":
                    command = [sys.executable, "-c",
                               "from kernel_case_suite import run_guarded_test; "
                               "import sys; run_guarded_test(sys.argv[1], 'musa')", str(test_file)]
                result = subprocess.run(
                    command,
                    cwd=str(self.workdir),
                    capture_output=True,
                    text=True,
                    timeout=self.test_timeout_s,
                )
                from ..case_suite import RESULT_PREFIX
                for line in result.stdout.splitlines():
                    if line.startswith(RESULT_PREFIX):
                        rows = json.loads(line[len(RESULT_PREFIX):])
                        if not isinstance(rows, list) or not rows:
                            return False, result.stdout, self._failure_diagnostic(result) or (
                                "Explicit case report is empty or invalid")
                        self.last_case_results = rows
                        self.logger.info("Explicit case coverage: %s", [(row["case_key"], row["status"]) for row in rows])
                        if any(row["status"] != "passed" for row in rows):
                            return False, result.stdout, self._failure_diagnostic(result) or (
                                "An explicit test case failed or was missing")
                from ..case_suite import SUITE_MARKER
                if SUITE_MARKER in test_file.read_text() and not self.last_case_results:
                    return False, result.stdout, self._failure_diagnostic(result) or (
                        "Explicit case suite did not report coverage")
                if result.returncode != 0:
                    self.logger.error(
                        "Test %s failed. Exit code: %s, stdout: %s, stderr: %s",
                        test_file.name,
                        result.returncode,
                        result.stdout[:2000],
                        result.stderr[:2000],
                    )
                    return False, result.stdout, result.stderr
                self.logger.info("Test %s passed", test_file.name)
                if self._reference_requires_chunking():
                    self.logger.info(
                        "Skipping remaining generated tests for %s: the explicit case suite passed with a "
                        "chunked reference (an output of >= 2**31 elements is unsupported as a full-shape "
                        "MUSA reference), so a full-shape comparison in a generated test is not authoritative",
                        test_file.name,
                    )
                    return True, result.stdout, result.stderr

            return True, result.stdout, result.stderr

        except subprocess.TimeoutExpired:
            self.logger.error("Test timed out")
            return (
                False,
                "",
                f"Test execution timed out after {self.test_timeout_s} seconds",
            )
        except Exception as e:
            self.logger.error(f"Test execution error: {e}")
            return False, "", str(e)

    def _call_llm(self, messages: list[dict[str, str]], **kwargs) -> str:
        return self._call_llm_detailed(messages, **kwargs).content

    def _call_llm_detailed(
        self, messages: list[dict[str, str]], **kwargs
    ) -> LLMCallResult:
        response = request_completion(
            self.provider, self.openai_model, messages,
            use_high_reasoning=self.high_reasoning_effort, **kwargs,
        )
        return LLMCallResult.from_response(response)

    def _refinement_history(self) -> str:
        if not self.history:
            return ""
        parts = ["\n\nPREVIOUS ATTEMPTS:\n"]
        for number, record in enumerate(self.history, start=1):
            prior = record["kernel_code"]
            if isinstance(prior, dict):
                prior = KernelBundle(prior).render_for_prompt()
            parts.append(f"\nAttempt {number}:\nKernel code:\n{prior[:500]}...\n")
            for stream, title, limit in (("stderr", "Error", 2000), ("stdout", "Output", 1000)):
                if record.get(stream):
                    parts.append(f"{title}: {record[stream][:limit]}\n")
        return "".join(parts)

    def _decode_refinement(self, text: str) -> tuple[str | KernelBundle | None, str | None]:
        try:
            if self._kernel_backend.name == "musa":
                candidate = extract_kernel_bundle(text)
            else:
                candidate = self._extract_code_from_response(
                    text, prefer_kernel_function=getattr(self, "_has_multiple_tests", False)
                )
            return candidate, self._validate_kernel_candidate(candidate)
        except ValueError as exc:
            return None, str(exc)

    def _request_refinement(self, prompt: str) -> str | KernelBundle:
        thread = [{"role": "user", "content": prompt}]
        text = ""
        for index in range(MAX_CONTINUATIONS + 1):
            segment = self._call_llm_detailed(thread, max_tokens=self.output_cap)
            text += segment.content
            candidate, reason = self._decode_refinement(text)
            if reason and index < MAX_CONTINUATIONS and _looks_truncated(
                segment, reason, self._truncation_threshold
            ):
                truncated = self.log_dir / f"refinement_truncated_{len(self.history)}_{index}.txt"
                truncated.write_text(segment.content, encoding="utf-8")
                self.logger.warning(
                    "Truncated MUSA refinement (cont=%d, completion_tokens=%s, "
                    "finish_reason=%s); requesting continuation",
                    index, segment.completion_tokens, segment.finish_reason,
                )
                thread.extend(continuation_turn(segment.content))
                continue

            # Raw source may proceed to compiler diagnostics. Incomplete native
            # bundles must go through regeneration on the next worker round.
            if candidate and (not reason or not isinstance(candidate, KernelBundle)):
                return candidate
            rejected = self.log_dir / f"refinement_rejected_{len(self.history)}_0.txt"
            rejected.write_text(segment.content if reason else "", encoding="utf-8")
            raise ValueError(f"Malformed LLM kernel response: {reason or 'no response'}")

    def _refine_kernel(
        self,
        kernel_code: str | KernelBundle,
        error_info: dict[str, str],
        problem_description: str,
        test_code: str,
    ) -> str | KernelBundle:
        """Ask the model for a candidate that addresses the verification failure."""
        if self.provider:
            try:
                self.logger.info(f"Refining kernel using {self.openai_model}")
                prompt = self.prompt_manager.render_kernel_refinement_prompt(
                    problem_description=problem_description,
                    test_code=test_code,
                    kernel_code=(
                        kernel_code.render_for_prompt()
                        if isinstance(kernel_code, KernelBundle)
                        else kernel_code
                    ),
                    error_info=error_info,
                    history_context=self._refinement_history(),
                    no_cusolver=self.no_cusolver,
                )
                candidate = self._request_refinement(prompt)
                self.logger.info(f"Successfully refined kernel using {self.openai_model}")
                return candidate
            except Exception as exc:
                if "Malformed LLM kernel response" in str(exc):
                    raise
                self.logger.error(f"Error refining kernel with LLM API: {exc}")

        self.logger.info("Refining kernel (mock implementation)")
        if "error" in error_info.get("stderr", "").lower() and isinstance(kernel_code, str):
            return f"# Refinement attempt {len(self.history) + 1}\n{kernel_code}"
        return kernel_code

    @staticmethod
    def _recorded_source(kernel: str | KernelBundle) -> str | dict[str, str]:
        return dict(kernel.files) if isinstance(kernel, KernelBundle) else kernel

    def _log_round(
        self,
        round_num: int,
        success: bool,
        kernel_code: str | KernelBundle,
        stdout: str,
        stderr: str,
    ):
        """Log the results of a verification round."""
        round_data = {
            "round": round_num,
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "kernel_code": self._recorded_source(kernel_code),
            "stdout": stdout,
            "stderr": stderr,
        }

        write_json_snapshot(self.log_dir / f"round_{round_num}.json", round_data)
        self.history.append(round_data)

    def _failed_run(self, rounds: int, **details) -> dict[str, Any]:
        return {"worker_id": self.worker_id, "success": False, "rounds": rounds,
                "history": list(self.history), **details}

    def _malformed_error_info(
        self, reason: str, last_stdout: str, last_stderr: str
    ) -> dict[str, Any]:
        """Build error_info for a round recovering from a malformed LLM response.

        The instruction is chosen by failure class (fix P1 B) so a
        kernel-understanding model is never asked to interpret a raw format
        diagnostic ("missing required files: ...") it was not trained on. The
        previous real test output is carried along so the model can fix both
        format and semantics in the same regeneration.
        """
        kind = _classify_malformed(reason)
        if kind == "content":
            nudge = (
                "The previous generation produced no extractable kernel code. "
                "Produce a fresh, complete implementation."
            )
        elif kind == "format":
            nudge = _FORMAT_NUDGE
        else:  # semantic: operator/contract defect, in the model's domain
            nudge = reason
        output = RefinementFeedback(last_stdout, last_stderr).bounded_output()
        stderr = output["stderr"]
        return {**output, "stderr": f"{stderr}\n\n{nudge}" if stderr else nudge,
                "history": list(self.history)}

    def _candidate_error(self, kernel: str | KernelBundle) -> str | None:
        reason = self._validate_kernel_candidate(kernel)
        return f"{_MALFORMED_RESPONSE}: {reason}" if reason else None

    def _propose_refinement(
        self,
        kernel: str | KernelBundle,
        error_info: dict[str, Any],
        problem: str,
        tests: list[str],
    ) -> tuple[str | KernelBundle, str | None]:
        candidate = kernel
        try:
            candidate = self._refine_kernel(
                kernel, error_info, problem, format_test_code_for_llm(tests),
            )
            error = self._candidate_error(candidate)
        except ValueError as exc:
            error = str(exc)
            if _MALFORMED_RESPONSE not in error:
                raise
        return candidate, error

    def run(
        self,
        kernel_code: str | KernelBundle,
        test_code: list[str],
        problem_description: str,
        success_event: mp.Event,
    ) -> dict[str, Any]:
        """
        Run verification and refinement loop.

        Args:
            kernel_code: Initial kernel implementation
            test_code: List of test code strings (primary + additional tests)
            problem_description: Problem description for context
            success_event: Shared event to check if another worker succeeded

        Returns:
            Dictionary with results
        """
        self.logger.info(f"Starting verification for worker {self.worker_id}")
        test_error = self._test_validation_error(test_code)
        if test_error:
            self.logger.error(test_error)
            return self._failed_run(0, error=test_error, failure_kind="invalid_correctness_test")
        self._has_multiple_tests = len(test_code) > 1

        t_start = time.monotonic()
        current_kernel = kernel_code
        # Fix P1 (B): a malformed response no longer terminates the run. The
        # reason is carried across rounds and consumed as one attempt each.
        last_stdout = last_stderr = ""
        pending_malformed = self._candidate_error(current_kernel)
        if pending_malformed:
            self.logger.warning(
                f"❌ seed {pending_malformed}; round 1 will regenerate from it"
            )

        for round_num in range(self.max_rounds):
            # Check if another worker has succeeded
            if success_event.is_set():
                self.logger.info("Another worker succeeded, stopping")
                return {
                    "worker_id": self.worker_id,
                    "success": False,
                    "stopped_early": True,
                    "rounds": round_num,
                }

            # Fix P1 (F): explicit whole-run wall-clock budget. With malformed
            # responses now consuming rounds instead of terminating, the round
            # cap alone can no longer bound wall time.
            if self.round_budget_s and time.monotonic() - t_start > self.round_budget_s:
                self.logger.warning(
                    "Run budget exceeded after %.0f s (limit %d s)",
                    time.monotonic() - t_start, self.round_budget_s,
                )
                return self._failed_run(round_num, budget_exceeded=True)

            if pending_malformed is None:
                self.logger.info(f"Round {round_num + 1}/{self.max_rounds}")

                # Write files - test only on first round, kernel every round
                if round_num == 0:
                    # First round: write both kernel and test(s)
                    self._write_files(current_kernel, test_code)
                else:
                    # Subsequent rounds: only update kernel, test remains unchanged
                    self._write_kernel(current_kernel)

                # Run verification (additional tests chained automatically by _run_test)
                success, stdout, stderr, violation = self._single_verification_pass(
                    current_kernel
                )

                if violation:
                    success, stdout, stderr = False, "", violation

                # Log round
                self._log_round(round_num + 1, success, current_kernel, stdout, stderr)

                if success:
                    self.logger.info(
                        f"Success! Kernel passed test in round {round_num + 1}"
                    )
                    return {
                        "worker_id": self.worker_id,
                        "success": True,
                        "case_results": getattr(self, "last_case_results", []),
                        "kernel_code": self._recorded_source(current_kernel),
                        "rounds": round_num + 1,
                        "history": list(self.history),
                    }

                last_stdout, last_stderr = stdout, stderr
                # Fix P0 (E): bound error text so a runaway stdout/stderr cannot
                # push the next refinement prompt over the server prompt limit.
                error_info = {
                    **RefinementFeedback(stdout, stderr).bounded_output(),
                    "history": list(self.history),
                }
                # Binding audit: numeric mismatches carry no cause -- a
                # wrongly bound parameter and a rewritten activation formula
                # produce the same aggregate statistics, so the refinement
                # model can keep fixing one while introducing the other.
                # Name the tensor every parameter actually received, and the
                # two failure classes separate.
                if self._binding_audit_wanted(
                    stdout, stderr, getattr(self, "last_case_results", [])
                ):
                    audit = self._binding_audit_report(problem_description)
                    if audit:
                        error_info["stderr"] = (
                            f"{error_info['stderr']}\n\n{audit}"
                            if error_info["stderr"] else audit
                        )
            else:
                # Fix P1 (B): malformed recovery round. The previous kernel was
                # not regenerated successfully, so skip verification and
                # regenerate with a prompt tailored to the malformed class.
                self.logger.info(
                    f"Round {round_num + 1}/{self.max_rounds} (malformed recovery)"
                )
                self._log_round(round_num + 1, False, current_kernel, "", pending_malformed)
                error_info = self._malformed_error_info(
                    pending_malformed, last_stdout, last_stderr
                )

            current_kernel, pending_malformed = self._propose_refinement(
                current_kernel, error_info, problem_description, test_code,
            )
            if pending_malformed:
                self.logger.warning(f"❌ {pending_malformed}")

        # Max rounds reached without success
        self.logger.warning(f"Max rounds ({self.max_rounds}) reached without success")
        return self._failed_run(self.max_rounds, max_rounds_reached=True)

    def _single_verification_pass(
        self, kernel_code: str | KernelBundle
    ) -> tuple[bool, str, str, str | None]:
        """
        Run a single verification pass on the kernel.

        Returns:
            Tuple of (success, stdout, stderr, violation_message)
            - violation_message is set if PyTorch usage detected, None otherwise
        """
        self.last_case_results = []
        violation = self._detect_pytorch_compute(kernel_code)
        if violation:
            message = f"Disallowed PyTorch usage detected: {violation}"
            self.logger.error(message)
            return False, "", message, message

        if self._kernel_backend.name == "musa":
            reason = validate_template_instantiations(kernel_code)
            inst_arities = collect_template_instantiation_arities(kernel_code)
            if reason:
                prev_map = getattr(self, "_inst_arities", {})
                drift = [
                    (fn, name, prev, cur)
                    for (fn, name), cur in inst_arities.items()
                    if (prev := prev_map.get((fn, name))) is not None
                    and cur != prev
                ]
                if drift:
                    detail = "; ".join(
                        f"{fn}: instantiation of '{name}' changed from {prev} to {cur} arguments"
                        for fn, name, prev, cur in drift
                    )
                    reason += (
                        f" ({detail}. The template declaration itself did not change; "
                        f"copy its parameter list verbatim instead of adding or "
                        f"removing arguments.)"
                    )
                self._inst_arities = inst_arities
                self.logger.error(reason)
                return False, "", reason, None
            self._inst_arities = inst_arities

        from ..case_suite import SUITE_MARKER
        has_suite = any(SUITE_MARKER in path.read_text() for path in self.test_files if path.exists())
        success, stdout, stderr = (
            self._run_test()
            if has_suite or os.getenv("KA_PROCESS_USE_SYS_EXECUTABLE", "1") == "1"
            else run_test_scripts(
                self.logger,
                self.workdir,
                self.test_files,
            )
        )

        return success, stdout, stderr, None

    def verify_with_refinement(
        self,
        kernel_code: str | KernelBundle,
        test_code: list[str],
        problem_description: str,
        max_refine_attempts: int = 3,
    ) -> tuple[bool, str | KernelBundle, str]:
        """
        Verify kernel correctness with refinement attempts.

        This is a simpler API for single-pass verification with refinement,
        useful for optimization loops that manage their own iteration.

        Args:
            kernel_code: Kernel code to verify
            test_code: List of test code strings (primary + additional tests)
            problem_description: Problem description for refinement context
            max_refine_attempts: Maximum refinement attempts if verification fails

        Returns:
            Tuple of (success, final_kernel_code, error_feedback)
            - success: Whether the kernel passed verification
            - final_kernel_code: The verified (possibly refined) kernel
            - error_feedback: Error message if failed, empty string if success
        """
        self._has_multiple_tests = len(test_code) > 1
        self.last_case_results = []

        test_error = self._test_validation_error(test_code)
        if test_error:
            self.logger.error(test_error)
            return False, kernel_code, test_error

        malformed = self._candidate_error(kernel_code)
        if malformed:
            self.logger.warning(f"❌ {malformed}")
            return False, kernel_code, malformed

        current_kernel = kernel_code
        self._write_files(current_kernel, test_code)
        success, stdout, stderr, violation = self._single_verification_pass(current_kernel)
        if violation:
            self._log_round(0, False, current_kernel, stdout, stderr)
            return False, current_kernel, violation
        if success:
            self.logger.info("✅ Verification passed on first attempt")
            return True, current_kernel, ""

        feedback = RefinementFeedback(stdout, stderr)
        for attempt in range(1, max_refine_attempts + 1):
            self.logger.info(f"Refinement attempt {attempt}/{max_refine_attempts}...")
            proposed, malformed = self._propose_refinement(
                current_kernel, feedback.optimization_error(), problem_description, test_code,
            )
            if malformed:
                self.logger.warning(f"❌ {malformed}")
                return False, current_kernel, malformed

            current_kernel = proposed
            self._write_kernel(current_kernel)
            success, stdout, stderr, violation = self._single_verification_pass(current_kernel)
            if success and not violation:
                self.logger.info(f"✅ Verification passed after refinement (attempt {attempt})")
                return True, current_kernel, ""
            feedback = RefinementFeedback(stdout, stderr)

        error_feedback = (
            f"Verification failed after {max_refine_attempts} refinement attempts:\n"
            f"{feedback.primary_output()[:2000]}"
        )
        self.logger.warning(f"❌ {error_feedback[:200]}...")
        return False, current_kernel, error_feedback
