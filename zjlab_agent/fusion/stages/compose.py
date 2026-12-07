#!/usr/bin/env python3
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
"""
Compose an end-to-end backend kernel for the original KernelBench problem by
leveraging:
  1) Fuser's subgraphs JSON (decomposition + shapes)
  2) ZJlabAgent-generated backend kernels for those subgraphs

We call an LLM to synthesize a final composed kernel that matches the original
problem semantics, returning one complete Python file that exposes
`kernel_function(...)`. Triton uses a single Python file; native MUSA uses a
validated four-file extension bundle and a self-test.

Usage:
  python -m zjlab_agent.fusion.stages.compose \
      --problem /abs/path/to/kernelbench_problem.py \
      --subgraphs /abs/path/to/subgraphs.json \
      --kernels-summary /abs/path/to/kernels_out/summary.json \
      [--model gpt-5] [--out-dir ./compose_out] [--verify]

Notes:
- Requires an available LLM provider configured via ZJlabAgent providers
  (e.g., OPENAI_API_KEY for OpenAI models).
- Writes composed Python file to <out-dir>/composed_kernel.py and a
composition summary JSON.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from zjlab_agent.fusion.subgraph_specs import InvalidSubgraphArtifact, read_subgraph_artifact
from zjlab_agent.targets.devices import (
    PlatformConfig,
)
from zjlab_agent.artifacts.bundles import write_bundle_files
from zjlab_agent.targets.backends import (
    KernelBundle,
    resolve_kernel_target,
    KernelBackendConfig,
    extract_kernel_bundle,
)

# Reuse ZJlabAgent provider stack for LLM calls
try:
    from utils.providers.models import get_model_provider
except Exception:
    get_model_provider = None  # type: ignore

# Reuse extractor to capture clean python code blocks
from ..composition_prompts import (
    build_composition_prompt as _build_composition_prompt,
    build_musa_composition_prompt as _build_musa_composition_prompt,
    build_musa_refinement_prompt as _build_musa_refinement_prompt,
    build_refinement_prompt as _build_refinement_prompt,
)
from ..triton_repairs import repair_triton_source
from ..cli_options import add_source_backend, add_target_platform
from zjlab_agent.llm_output.composition_code import extract_single_python_file

# Reuse Fuser runner for optional verification
from ..runner import RunResult, run_bundle_candidate, run_candidate


@dataclass
class KernelItem:
    subgraph_id: str
    kernel_path: Path
    code: str
    files: dict[str, str]
    kernel_backend: str = "triton"


def _load_kernels_from_summary(
    summary_path: Path, expected_backend: str = "triton"
) -> list[KernelItem]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("kernels summary must be a JSON array (from dispatch step)")
    items: list[KernelItem] = []
    summary_dir = summary_path.parent
    for it in data:
        if not isinstance(it, dict):
            continue
        if not it.get("success"):
            # Skip failed generations
            continue
        sid = str(it.get("id", ""))
        item_backend = str(it.get("kernel_backend") or "triton")
        if item_backend != expected_backend:
            raise SystemExit(
                f"summary backend mismatch for {sid or '<unknown>'}: "
                f"expected {expected_backend}, got {item_backend}"
            )
        kpath_str = it.get("kernel_path") or ""
        if not sid or not kpath_str:
            continue
        kpath = Path(kpath_str)
        # If path is relative, resolve it relative to summary.json location
        if not kpath.is_absolute():
            kpath = summary_dir / kpath
        if not kpath.is_file():
            continue
        artifact_dir = it.get("artifact_dir")
        files: dict[str, str] = {}
        file_map = it.get("files")
        if isinstance(file_map, dict):
            for name, raw_path in file_map.items():
                path = Path(str(raw_path))
                if not path.is_absolute():
                    path = summary_dir / path
                if path.is_file():
                    files[str(name)] = path.read_text(encoding="utf-8")
        if not files and artifact_dir:
            adir = Path(str(artifact_dir))
            if not adir.is_absolute():
                adir = summary_dir / adir
            if adir.is_dir():
                for path in adir.iterdir():
                    if path.is_file() and path.name not in {"problem.txt"}:
                        files[path.name] = path.read_text(encoding="utf-8")
        if not files:
            files = {"kernel.py": kpath.read_text(encoding="utf-8")}
        code = files["kernel.py"] if "kernel.py" in files else kpath.read_text(encoding="utf-8")
        items.append(
            KernelItem(
                subgraph_id=sid,
                kernel_path=kpath,
                code=code,
                files=files,
                kernel_backend=item_backend,
            )
        )
    if not items:
        raise SystemExit("no successful kernels in summary.json")
    return items


def _write_bundle(bundle: KernelBundle, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = write_bundle_files(bundle, out_dir)
    return {name: str(path.resolve()) for name, path in files.items()}


def _verification_fields(run: RunResult) -> dict[str, Any]:
    return {
        "verify_rc": run.rc,
        "verify_passed": run.passed,
        "verify_reason": run.reason,
        "validator": run.validator_used,
        "stdout_path": str(run.stdout_path),
        "stderr_path": str(run.stderr_path),
    }


@dataclass(frozen=True)
class CompositionInputs:
    problem: str
    subgraphs: list
    kernels: list[KernelItem]

    @classmethod
    def load(
        cls, problem_path: Path, subgraphs_path: Path, summary_path: Path, backend: str,
    ) -> CompositionInputs:
        problem = problem_path.read_text(encoding="utf-8")
        try:
            subgraphs = read_subgraph_artifact(subgraphs_path)
        except InvalidSubgraphArtifact as error:
            raise SystemExit(str(error)) from None
        return cls(problem, subgraphs, _load_kernels_from_summary(summary_path, backend))


def _triton_prompt(
    inputs: CompositionInputs, platform: PlatformConfig, previous: str | None, verification: dict[str, Any],
) -> str:
    if previous is None:
        return _build_composition_prompt(
            inputs.problem, inputs.subgraphs, inputs.kernels, target_platform=platform,
        )

    tails = {"stderr_tail": "", "stdout_tail": ""}
    try:
        for stream in ("stderr", "stdout"):
            location = verification.get(f"{stream}_path")
            if location:
                tails[f"{stream}_tail"] = Path(location).read_text(encoding="utf-8", errors="ignore")[-2000:]
    except Exception:
        pass
    return _build_refinement_prompt(
        inputs.problem, inputs.subgraphs, inputs.kernels,
        previous_code=previous, error_info=tails, target_platform=platform,
    )


def _musa_prompt(
    inputs: CompositionInputs, platform: PlatformConfig, previous: KernelBundle | None, verification: dict[str, Any],
) -> str:
    if previous is None:
        return _build_musa_composition_prompt(
            inputs.problem, inputs.subgraphs, inputs.kernels, target_platform=platform,
        )
    return _build_musa_refinement_prompt(
        inputs.problem, inputs.subgraphs, previous,
        {stream: str(verification.get(f"{stream}_tail", "")) for stream in ("stdout", "stderr")},
        target_platform=platform,
    )


def _check_triton_reply(raw: str, platform: PlatformConfig, attempt: Path, runs: Path, verify: bool):
    code, _ = repair_triton_source(extract_single_python_file(raw).code, platform)
    source_path = attempt.with_suffix(".py")
    source_path.write_text(code, encoding="utf-8")
    if not verify:
        return code, {}, True
    run = run_candidate(
        artifacts_code_path=source_path, run_root=runs,
        timeout_s=2400, isolated=False, deny_network=False,
    )
    return code, _verification_fields(run), run.passed


def _musa_error(reason: str) -> dict[str, Any]:
    return {"verify_passed": False, "verify_reason": reason, "stderr_tail": reason, "stdout_tail": ""}


def _check_musa_reply(
    raw: str, backend: KernelBackendConfig, attempt: Path, runs: Path, verify: bool, previous: KernelBundle | None,
):
    bundle = extract_kernel_bundle(raw)
    if bundle is None:
        return previous, _musa_error("MUSA response did not contain FILE blocks"), False
    try:
        bundle.require(backend)
    except ValueError as error:
        return bundle, _musa_error(str(error)), False

    _write_bundle(bundle, attempt)
    if not verify:
        return bundle, {"verify_passed": True}, True
    run = run_bundle_candidate(
        bundle, run_root=runs, timeout_s=backend.verification_timeout_s,
        isolated=False, deny_network=False, entrypoint="kernel.py",
    )
    tails = {"stdout_tail": "", "stderr_tail": ""}
    try:
        for stream, source in (("stdout", run.stdout_path), ("stderr", run.stderr_path)):
            tails[f"{stream}_tail"] = source.read_text(encoding="utf-8")[-4000:]
    except Exception:
        pass
    return bundle, {**_verification_fields(run), **tails}, run.passed


def _publish_composition(
    out_dir: Path, candidate: str | KernelBundle | None, native: bool, metadata: dict[str, Any],
    verification: dict[str, Any], verify: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {"success": bool(verification.get("verify_passed", not verify))}
    if native:
        if candidate is None:
            raise SystemExit("MUSA composer did not produce a valid bundle")
        bundle_dir = out_dir / "composed_bundle"
        files = _write_bundle(candidate, bundle_dir)
        result.update(composed_path=files.get("kernel.py"), artifact_dir=str(bundle_dir.resolve()), files=files)
    else:
        path = out_dir / "composed_kernel.py"
        path.write_text(candidate or "", encoding="utf-8")
        result["composed_path"] = str(path.resolve())
    result.update(metadata)
    result.update(verification)
    (out_dir / "composition_summary.json").write_text(
        json.dumps(result, indent=2, default=str if native else None), encoding="utf-8",
    )
    return result


def compose(
    problem_path: Path,
    subgraphs_path: Path,
    kernels_summary_path: Path,
    out_dir: Path,
    model_name: str,
    verify: bool = False,
    max_iters: int = 5,
    target_platform: str = "cuda",
    kernel_backend: str = "triton",
) -> dict[str, Any]:
    if get_model_provider is None:
        raise SystemExit("ZJlabAgent providers unavailable; ensure package import and dependencies")
    if max_iters < 1:
        raise ValueError("max_iters must allow at least one composition attempt")

    out_dir.mkdir(parents=True, exist_ok=True)
    platform, backend = resolve_kernel_target(target_platform, kernel_backend)

    native = backend.name == "musa"
    provider = None if native else get_model_provider(model_name)
    inputs = CompositionInputs.load(problem_path, subgraphs_path, kernels_summary_path, backend.name)
    if native:
        provider = get_model_provider(model_name)

    attempts = out_dir / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    runs = out_dir / "runs"
    candidate = None
    verification: dict[str, Any] = {}
    render = _musa_prompt if native else _triton_prompt

    for round_num in range(1, max_iters + 1):
        prompt = render(inputs, platform, candidate, verification)
        attempt = attempts / f"attempt_{round_num}"
        attempt.with_suffix(".prompt.txt").write_text(prompt, encoding="utf-8")
        response = provider.get_response(
            model_name, [{"role": "user", "content": prompt}], max_tokens=50000,
        )
        usage = response.usage
        raw = response.content or ""
        if native:
            candidate, verification, complete = _check_musa_reply(raw, backend, attempt, runs, verify, candidate)
        else:
            candidate, verification, complete = _check_triton_reply(raw, platform, attempt, runs, verify)
        if complete:
            break

    metadata = dict(
        model=model_name, usage=usage, rounds=round_num,
        target_platform=target_platform, kernel_backend=backend.name,
    )
    return _publish_composition(out_dir, candidate, native, metadata, verification, verify)


def _compose_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compose an end-to-end backend kernel from subgraphs + generated kernels"
    )
    p.add_argument(
        "--problem", required=True, help="Absolute path to KernelBench problem file"
    )
    p.add_argument(
        "--subgraphs", required=True, help="Path to subgraphs.json from Fuser"
    )
    p.add_argument(
        "--kernels-summary",
        required=True,
        help="Path to summary.json from dispatch step",
    )
    p.add_argument(
        "--out-dir",
        default="compose_out",
        help="Output directory for composed artifacts",
    )
    p.add_argument(
        "--model", default=os.getenv("OPENAI_MODEL") or "gpt-5", help="LLM model name"
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Execute generated file and check PASS sentinel",
    )
    add_target_platform(p, help_text="Target platform (default: cuda)")
    add_source_backend(p)
    p.add_argument("--max-iters", type=int, default=5, help="Max LLM refinement rounds")
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    options = vars(_compose_parser().parse_args(argv))
    required_files = (
        ("problem", "problem file"),
        ("subgraphs", "subgraphs file"),
        ("kernels_summary", "kernels summary"),
    )
    paths = {f"{key}_path": Path(options.pop(key)).resolve() for key, _ in required_files}
    out_dir = Path(options.pop("out_dir")).resolve()
    for key, description in required_files:
        path = paths[f"{key}_path"]
        if not path.is_file():
            print(f"{description} not found: {path}")
            return 2

    try:
        result = compose(
            **paths, out_dir=out_dir, model_name=options.pop("model"), **options,
        )
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(f"compose failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
