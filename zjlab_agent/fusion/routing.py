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
Auto-routing agent that decides whether to:
  - Solve a KernelBench-style problem directly with ZJlabAgent
  - Or run the full Fuser pipeline (extract → dispatch → compose)

Decision is based on a lightweight static analysis of the problem file:
  - Parse the problem as Python AST, inspect Model.__init__/forward
  - Count presence of ops commonly hard to fuse (conv_transpose2d, attention, group_norm chains)
  - Detect control flow in forward (if/for/while)
  - Approximate operation chain length (number of sequential transformations)

Routing policy (conservative):
  - Route to Fuser if any of:
      * attention-like patterns (softmax over QK, multihead attention, einsum with bmm)
      * conv_transpose2d present
      * group_norm used together with conv/conv_transpose or long chains (>=4 steps)
      * explicit control flow in forward
  - Otherwise route to ZJlabAgent directly

If the chosen path fails, the agent can optionally fall back to the other path.

CLI:
  python -m zjlab_agent.fusion.routing --problem /abs/path/to/problem.py \
      [--ka-model gpt-5] [--extract-model gpt-5] [--dispatch-model o4-mini] [--compose-model o4-mini] \
      [--verify] [--no-fallback]

Returns a JSON summary to stdout and writes the generated kernel path (if available).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from zjlab_agent.fusion.stages.pipeline import run_pipeline
from utils.config_injectable import config_injectable

# Local imports (available inside repo)
from zjlab_agent import KernelGenerationAgent
from zjlab_agent.artifacts.files import write_json_snapshot
from zjlab_agent.targets.backends import resolve_kernel_target
from utils.providers.models import get_model_provider, is_model_available


from .cli_options import add_generation_limits, add_source_backend, add_target_platform
from .config import RoutingOptions
from .problem_analysis import Complexity as Complexity
from .problem_analysis import analyze_problem_code as analyze_problem_code
from .route_advice import parse_route_advice, route_messages
from .route_execution import RouteResult as RouteResult
from .route_execution import generation_result, generation_session, pipeline_result, run_route


_ROUTER_CACHE_PATH = Path.cwd() / ".fuse" / "router_cache.json"
_ROUTE_ORDER = {
    "kernelagent": ("kernelagent", "fuser"),
    "kernel_then_fuser": ("kernelagent", "fuser"),
    "fuser": ("fuser", "kernelagent"),
    "fuser_then_kernel": ("fuser", "kernelagent"),
}


def _load_router_cache() -> dict[str, Any]:
    try:
        records = json.loads(_ROUTER_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return records if isinstance(records, dict) else {}


def _save_router_cache(cache: dict[str, Any]) -> None:
    try:
        write_json_snapshot(_ROUTER_CACHE_PATH, cache)
    except (OSError, ValueError, TypeError, RecursionError):
        pass


def _validate_cfg_models(cfg: dict[str, Any]) -> None:
    """Keep model choices with a ready provider, checking each name once."""
    readiness: dict[str, bool] = {}

    def ready(model: Any) -> bool:
        if not isinstance(model, str):
            return False
        if model not in readiness:
            readiness[model] = is_model_available(model)
        return readiness[model]

    if (ka_model := cfg.get("ka_model")) and not ready(ka_model):
        del cfg["ka_model"]

    if models := cfg.get("llm_models"):
        available_roles = {role: model for role, model in models.items() if ready(model)}
        if available_roles:
            cfg["llm_models"] = available_roles
        else:
            del cfg["llm_models"]


@config_injectable
class AutoKernelRouter(RoutingOptions):
    def __init__(
        self,
        ka_model: str | None = None,
        ka_num_workers: int = 4,
        ka_max_rounds: int = 10,
        ka_high_reasoning: bool = True,
        # Router LLM
        router_model: str | None = "gpt-5",
        router_high_reasoning: bool = True,
        router_temperature: float = 0.2,
        router_max_tokens: int = 700,
        extract_model: str = "gpt-5",
        dispatch_model: str = "o4-mini",
        compose_model: str = "o4-mini",
        workers: int = 4,
        max_iters: int = 5,
        llm_timeout_s: int = 1200,
        run_timeout_s: int = 1200,
        compose_max_iters: int = 5,
        verify: bool = True,
        dispatch_jobs: int = 2,
        allow_fallback: bool = True,
        target_platform: str = "cuda",
        ignore_router_config: bool = False,
        use_router_cache: bool = True,
        no_cusolver: bool = False,
        test_timeout_s: int = 30,
        test_code: str | None = None,
        kernel_backend: str = "triton",
        ka_log_dir: str | None = None,
    ) -> None:
        super().__init__(
            extract_model, dispatch_model, compose_model, workers, max_iters,
            llm_timeout_s, run_timeout_s, compose_max_iters, verify, dispatch_jobs,
            ka_model, ka_num_workers, ka_max_rounds, ka_high_reasoning,
            router_model, router_high_reasoning, router_temperature, router_max_tokens,
        )
        self.allow_fallback = allow_fallback
        self.platform_config, self.kernel_backend_config = resolve_kernel_target(target_platform, kernel_backend)
        self.ignore_router_config = ignore_router_config
        self.use_router_cache = use_router_cache
        self.no_cusolver = no_cusolver
        self.test_timeout_s = test_timeout_s
        self.test_code = test_code
        self.ka_log_dir = ka_log_dir

    def _solve_with_kernelagent(
        self, problem_code: str, test_code: str | None = None
    ) -> RouteResult:
        with generation_session(
            KernelGenerationAgent, self.platform_config, self.kernel_backend_config,
            log_dir=self.ka_log_dir,
            no_cusolver=self.no_cusolver,
            test_timeout_s=self.run_timeout_s,
            **self.generator_arguments(),
        ) as agent:
            result = run_route(
                "kernelagent", "kernelagent",
                lambda: agent.generate_kernel(problem_description=problem_code, test_code=test_code),
            )
        return generation_result(result)

    def _solve_with_fuser(self, problem_path: Path) -> RouteResult:
        def compose() -> dict[str, Any]:
            return run_pipeline(
                problem_path=problem_path,
                **self.pipeline_arguments(),
                target_platform=self.platform_config.name,
                kernel_backend=self.kernel_backend_config.name,
                test_timeout_s=self.test_timeout_s,
            )

        return pipeline_result(run_route("fuser", "fuser_pipeline", compose), verify=self.verify)

    def _route_decision(
        self, problem_path: Path, code: str, complexity: Complexity
    ) -> tuple[str, dict[str, Any]]:
        cache = _load_router_cache() if self.use_router_cache else {}
        key = hashlib.sha256(code.encode("utf-8")).hexdigest()
        cached = cache.get(key)
        strategy = None
        route_config = {}
        if isinstance(cached, dict):
            strategy = str(cached.get("route_strategy") or cached.get("route") or "") or None
            route_config = cached.get("config") or {}

        if strategy is None:
            try:
                strategy, confidence, info = self._llm_decide_route(problem_path, code, complexity)
                if self.use_router_cache:
                    decision = info.get("parsed") or {"route_strategy": strategy, "confidence": confidence}
                    cache[key] = decision
                    route_config = decision.get("config") or {}
                    _validate_cfg_models(route_config)
                    _save_router_cache(cache)
            except Exception:
                pass
        if not isinstance(strategy, str) or strategy not in _ROUTE_ORDER:
            strategy = "fuser" if complexity.route_to_fuser() else "kernelagent"
        return strategy, route_config

    def _apply_route_config(self, config: dict[str, Any]) -> None:
        self.ka_max_rounds = int(config.get("ka_max_rounds", self.ka_max_rounds))
        self.ka_num_workers = int(config.get("ka_num_workers", self.ka_num_workers))
        if model := config.get("ka_model"):
            self.ka_model = str(model)
        jobs = config.get("fuser_dispatch_jobs")
        if jobs is not None:
            self.dispatch_jobs = jobs
        self.compose_max_iters = int(config.get("compose_max_iters", self.compose_max_iters))
        if "fuser_verify" in config:
            self.verify = bool(config["fuser_verify"])
        models = config.get("llm_models")
        if isinstance(models, dict):
            self.extract_model = str(models.get("extract", self.extract_model))
            self.dispatch_model = str(models.get("dispatch", self.dispatch_model))
            self.compose_model = str(models.get("compose", self.compose_model))

    def solve(self, problem_path: Path, test_code: str | None = None) -> RouteResult:
        code = problem_path.read_text(encoding="utf-8")
        checks = self.test_code if test_code is None else test_code
        strategy, route_config = self._route_decision(problem_path, code, analyze_problem_code(code))
        if isinstance(route_config, dict) and not self.ignore_router_config:
            self._apply_route_config(route_config)

        first, fallback = _ROUTE_ORDER[strategy]

        def run(route: str) -> RouteResult:
            if route == "kernelagent":
                return self._solve_with_kernelagent(code, test_code=checks)
            return self._solve_with_fuser(problem_path)

        result = run(first)
        if result.success or not self.allow_fallback:
            return result
        return run(fallback)

    def _llm_decide_route(
        self, problem_path: Path, code: str, cx: Complexity
    ) -> tuple[str | None, float | None, dict[str, Any]]:
        if not self.router_model:
            raise RuntimeError("router_model not specified")
        provider = get_model_provider(self.router_model)
        reply = provider.get_response(
            self.router_model, route_messages(problem_path, code, cx), **self.advisor_arguments(),
        )
        return parse_route_advice(reply.content or "")


def _routing_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Auto-router for KernelBench problems (ZJlabAgent vs Fuser)"
    )
    p.add_argument("--problem", required=True, help="Absolute path to the problem file")
    p.add_argument(
        "--test-paths",
        default=None,
        help="Path to an additional test file for the kernel agent",
    )
    p.add_argument(
        "--config",
        default=None,
        help="Path to AutoAgentRouter config file. When provided, all other CLI args are ignored.",
    )
    p.add_argument(
        "--ka-model",
        default=None,
        help="Model for ZJlabAgent (optional; uses env default if omitted)",
    )
    p.add_argument("--ka-workers", type=int, default=4)
    p.add_argument("--ka-rounds", type=int, default=10)
    p.add_argument("--no-ka-high-reasoning", action="store_true")
    p.add_argument("--test-timeout-s", type=int, default=30)
    p.add_argument("--router-model", default="gpt-5")
    p.add_argument("--no-router-high-reasoning", action="store_true")
    p.add_argument("--router-temp", type=float, default=0.2)
    p.add_argument("--router-max-tokens", type=int, default=700)
    p.add_argument("--extract-model", default="gpt-5")
    p.add_argument("--dispatch-model", default="o4-mini")
    p.add_argument("--compose-model", default="o4-mini")
    add_generation_limits(p)
    p.add_argument("--compose-max-iters", type=int, default=5)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--dispatch-jobs", type=int, default=2)
    p.add_argument("--no-fallback", action="store_true")
    p.add_argument(
        "--ignore-router-config",
        action="store_true",
        help="Ignore router config. Use CLI-provided model/config arguments",
    )
    p.add_argument(
        "--no-router-cache",
        action="store_true",
        help="Disable router cache (do not read from or write to cache)",
    )
    add_target_platform(p, help_text="Target platform (default: cuda)")
    add_source_backend(p)
    p.add_argument(
        "--no-cusolver",
        action="store_true",
        help="Disable cuSolver library usage in generated kernels",
    )
    return p


def _router_from_cli(args: argparse.Namespace, test_code: str | None) -> AutoKernelRouter:
    if args.config is not None:
        print(
            f"Using config file: {args.config} (other CLI args are ignored)",
            file=sys.stderr,
        )
        return AutoKernelRouter(config=args.config, test_code=test_code)

    options = vars(args).copy()
    for name in ("problem", "config", "test_paths"):
        options.pop(name)
    for flag, setting in (
        ("no_ka_high_reasoning", "ka_high_reasoning"),
        ("no_router_high_reasoning", "router_high_reasoning"),
        ("no_fallback", "allow_fallback"),
        ("no_router_cache", "use_router_cache"),
    ):
        options[setting] = not options.pop(flag)
    for flag, setting in (
        ("ka_workers", "ka_num_workers"),
        ("ka_rounds", "ka_max_rounds"),
        ("router_temp", "router_temperature"),
    ):
        options[setting] = options.pop(flag)
    # Shell callers historically pass the run budget as the router's test budget.
    options["test_timeout_s"] = options["run_timeout_s"]
    return AutoKernelRouter(**options, test_code=test_code)


def main(argv: list[str] | None = None) -> int:
    args = _routing_parser().parse_args(argv)

    # Load environment variables from .env file
    load_dotenv()

    problem_path = Path(args.problem).resolve()
    if not problem_path.is_file():
        print(f"problem not found: {problem_path}", file=sys.stderr)
        return 2

    # Read test code from --test-paths if provided
    test_code: str | None = None
    if args.test_paths:
        tp_path = Path(args.test_paths).resolve()
        if not tp_path.is_file():
            print(f"test file not found: {tp_path}", file=sys.stderr)
            return 2
        test_code = tp_path.read_text(encoding="utf-8")

    router = _router_from_cli(args, test_code)

    try:
        res = router.solve(problem_path)
    except BaseException as exc:  # include SystemExit
        # Always emit a final JSON summary for coverage tooling
        print(
            json.dumps(
                {
                    "route": None,
                    "success": False,
                    "details": {
                        "stage": "autorouter",
                        "error": str(exc),
                        "exception": exc.__class__.__name__,
                    },
                }
            ),
            flush=True,
        )
        return 1

    out: dict[str, Any] = {
        "route": res.route,
        "success": res.success,
        "details": res.details,
    }
    if res.kernel_code:
        out["kernel_code"] = res.kernel_code
    print(json.dumps(out, indent=2), flush=True)
    return 0 if res.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
