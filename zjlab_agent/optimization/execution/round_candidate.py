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


"""Request candidate source and hand it to the verification worker."""

from logging import Logger
from pathlib import Path

from zjlab_agent.targets.backends import KernelBundle, extract_kernel_bundle
from zjlab_agent.verification.candidate_validation import VerificationWorker


def request_candidate(
    worker: VerificationWorker, artifacts: Path, logger: Logger, prompt: str, round_num: int,
) -> str | None:
    prefix = f"round{round_num:03d}_opt"
    (artifacts / f"{prefix}_prompt.txt").write_text(prompt)
    logger.info(f"[{round_num}] Generating optimized kernel...")
    try:
        reply = worker._call_llm([{"role": "user", "content": prompt}], max_tokens=24576)
        (artifacts / f"{prefix}_reply.txt").write_text(reply)
        if worker._kernel_backend.name == "musa":
            source = extract_kernel_bundle(reply)
            code = source.render_for_prompt() if source else None
        else:
            code = worker._extract_code_from_response(reply)
        if code and len(code) >= 100:
            return code
        logger.warning(f"[{round_num}] Failed to extract valid kernel code")
    except Exception as error:
        logger.error(f"[{round_num}] LLM call failed: {error}")
    return None


def verify_candidate(
    worker: VerificationWorker, logger: Logger, round_num: int, source: str,
    tests: list[str], problem: str,
) -> tuple[bool, str, str]:
    logger.info(f"[{round_num}] Verifying correctness...")
    success, validated, feedback = worker.verify_with_refinement(
        kernel_code=source, test_code=tests, problem_description=problem,
    )
    result = validated.render_for_prompt() if isinstance(validated, KernelBundle) else validated
    if success:
        logger.info(f"[{round_num}] ✅ Correctness check passed")
    else:
        logger.warning(f"[{round_num}] ❌ Correctness check failed")
    return success, result, feedback
