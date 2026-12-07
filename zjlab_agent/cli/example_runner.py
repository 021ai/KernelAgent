#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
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

"""Run the shared generation and replay steps for the Triton demos."""

import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from zjlab_agent import KernelGenerationAgent


_SEPARATOR = "=" * 80


def _replay_generated_test(kernel: str, session: Path) -> None:
    test_code = (session / "test.py").read_text()
    print(f"\nGenerated Test Code:\n{_SEPARATOR}\n{test_code}\n{_SEPARATOR}")
    print("\nExecuting kernel test...", flush=True)
    search_paths = [str(session), str(Path.cwd())]
    if inherited := os.environ.get("PYTHONPATH"):
        search_paths.append(inherited)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(search_paths))
    with TemporaryDirectory(prefix="zjlab-example-") as directory:
        workspace = Path(directory)
        (workspace / "kernel.py").write_text(kernel, encoding="utf-8")
        test_path = workspace / "final_test.py"
        test_path.write_text(test_code, encoding="utf-8")
        subprocess.run([sys.executable, str(test_path)], cwd=workspace, env=environment, check=False)


def run_triton_example(
    problem_description: str,
    *,
    title: str,
    details: tuple[str, ...],
    label: str,
    output_file: Path,
) -> None:
    load_dotenv()
    agent = KernelGenerationAgent()
    operation = label[0].lower() + label[1:]
    try:
        print("\n".join((_SEPARATOR, title, *details, _SEPARATOR)))
        print(f"\nGenerating {operation} kernel...")
        started = time.time()
        result = agent.generate_kernel(problem_description, test_code=None)
        print(f"\nGeneration completed in {time.time() - started:.2f} seconds")

        if not result["success"]:
            print("\n✗ Failed to generate kernel")
            print(f"  Message: {result['message']}")
            print(f"  Session directory: {result['session_dir']}")
            if directory := result.get("session_dir"):
                problem = Path(directory) / "problem.txt"
                if problem.exists():
                    print(f"\n  Problem attempted:\n{problem.read_text()}")
            raise SystemExit(1)

        session = Path(result["session_dir"]).resolve()
        kernel = result["kernel_code"]
        print(f"\n✓ Successfully generated {operation} kernel!")
        print(f"  Worker {result['worker_id']} found solution in {result['rounds']} rounds")
        print(f"  Session directory: {result['session_dir']}")
        print(f"\n{_SEPARATOR}\nGenerated Kernel Code:\n{_SEPARATOR}\n{kernel}\n{_SEPARATOR}")
        output_file.write_text(kernel, encoding="utf-8")
        print(f"\n✓ Kernel saved to: {output_file}")
        print("\nRunning the generated test...")
        _replay_generated_test(kernel, session)
    finally:
        agent.cleanup()

    print(f"\n✓ {label} example completed!")
