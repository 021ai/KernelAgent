# Copyright (c) Meta Platforms, Inc. and affiliates.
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

from unittest.mock import patch

import pytest

from zjlab_agent.fusion.routing import _validate_cfg_models


@pytest.mark.parametrize(
    ("ready", "expected"),
    [
        (set(), {"other_option": 7}),
        ({"o4-mini"}, {"other_option": 7, "llm_models": {"dispatch": "o4-mini"}}),
        (
            {"gpt-5", "o4-mini"},
            {
                "other_option": 7,
                "ka_model": "gpt-5",
                "llm_models": {"extract": "gpt-5", "dispatch": "o4-mini"},
            },
        ),
    ],
    ids=["no-ready-provider", "partial-config", "all-models-ready"],
)
def test_route_model_readiness(ready, expected):
    config = {
        "ka_model": "gpt-5",
        "llm_models": {"extract": "gpt-5", "dispatch": "o4-mini", "invalid": 23},
        "other_option": 7,
    }
    with patch("zjlab_agent.fusion.routing.is_model_available", side_effect=ready.__contains__) as probe:
        _validate_cfg_models(config)

    assert config == expected
    assert [call.args for call in probe.call_args_list] == [("gpt-5",), ("o4-mini",)]


def test_route_advice_accepts_legacy_strategy_and_preserves_model_arguments(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from zjlab_agent.fusion import routing

    reply = 'Advice: {"route": " FUSER ", "confidence": 0.7, "config": {"ka_num_workers": 2}}'
    provider = SimpleNamespace(get_response=Mock(return_value=SimpleNamespace(content=reply)))
    monkeypatch.setattr(routing, "get_model_provider", lambda model: provider)
    router = routing.AutoKernelRouter(router_model="fixture", router_max_tokens=704)
    problem = tmp_path / "KernelBench" / "level2" / "operator.py"
    code = "def forward(x): return x.relu()"
    route, confidence, info = router._llm_decide_route(problem, code, routing.analyze_problem_code(code))

    assert (route, confidence) == ("fuser", 0.7)
    assert info["raw"] == reply
    assert info["parsed"]["config"] == {"ka_num_workers": 2}
    model, messages = provider.get_response.call_args.args
    assert model == "fixture"
    assert '\"level_hint\": \"level2\"' in messages[1]["content"]
    assert messages[1]["content"].endswith(f"```python\n{code}\n```\n")
    assert provider.get_response.call_args.kwargs == {
        "max_tokens": 704, "temperature": 0.2, "high_reasoning_effort": True,
    }


def test_invalid_cache_is_ignored_and_new_decision_can_be_read(tmp_path, monkeypatch):
    from zjlab_agent.fusion import routing

    path = tmp_path / "cache.json"
    monkeypatch.setattr(routing, "_ROUTER_CACHE_PATH", path)
    path.write_text("[]")
    assert routing._load_router_cache() == {}
    routing._save_router_cache({"example": {"route": "kernelagent"}})
    assert routing._load_router_cache() == {"example": {"route": "kernelagent"}}
    assert list(tmp_path.iterdir()) == [path]


def test_route_strategy_aliases_share_same_fallback_order(tmp_path, monkeypatch):
    from zjlab_agent.fusion import routing

    problem = tmp_path / "problem.py"
    problem.write_text("def forward(x): return x\n")
    router = routing.AutoKernelRouter(
        router_model=None, use_router_cache=False, target_platform="musa",
    )
    checks = []

    def direct(code, test_code):
        checks.append(("kernelagent", test_code))
        return routing.RouteResult("kernelagent", False, {})

    def fusion(path):
        checks.append(("fuser", path))
        return routing.RouteResult("fuser", False, {})

    monkeypatch.setattr(router, "_solve_with_kernelagent", direct)
    monkeypatch.setattr(router, "_solve_with_fuser", fusion)
    for strategy, order in (
        ("kernelagent", ("kernelagent", "fuser")),
        ("kernel_then_fuser", ("kernelagent", "fuser")),
        ("fuser", ("fuser", "kernelagent")),
        ("fuser_then_kernel", ("fuser", "kernelagent")),
    ):
        monkeypatch.setattr(router, "_llm_decide_route", lambda *args: (strategy, 1, {}))
        assert router.solve(problem, test_code="assert True").route == order[-1]
        assert [route for route, _ in checks] == list(order)
        assert ("kernelagent", "assert True") in checks
        checks.clear()


def test_route_calls_keep_failure_payload_and_composed_source(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from zjlab_agent.fusion import routing

    agent = Mock()
    agent.generate_kernel.side_effect = SystemExit(7)
    factory = Mock(return_value=agent)
    monkeypatch.setattr(routing, "KernelGenerationAgent", factory)
    source = tmp_path / "composed.py"
    source.write_text("result = 'ready'\n")
    payload = {"composition": {"verify_passed": True, "composed_path": source}, "trace": []}
    compose = Mock(return_value=payload)
    monkeypatch.setattr(routing, "run_pipeline", compose)
    router = routing.AutoKernelRouter(
        target_platform="musa", kernel_backend="musa", run_timeout_s=23, test_timeout_s=41,
    )

    failed = router._solve_with_kernelagent("problem", "check")
    fused = router._solve_with_fuser(tmp_path / "problem.py")

    assert not failed.success
    assert failed.details == {"stage": "kernelagent", "error": "7", "exception": "SystemExit"}
    assert factory.call_args.kwargs["test_timeout_s"] == 23
    agent.generate_kernel.assert_called_once_with(problem_description="problem", test_code="check")
    agent.cleanup.assert_called_once()
    assert fused.success
    assert fused.details is payload
    assert fused.kernel_code == source.read_text()
    assert compose.call_args.kwargs["test_timeout_s"] == 41
    assert compose.call_args.kwargs["target_platform"] == "musa"


def test_router_cli_forwards_config_and_legacy_run_budget(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from zjlab_agent.fusion import routing

    problem = tmp_path / "problem.py"
    problem.touch()
    test = tmp_path / "test.py"
    test.write_text("assert True")
    factory = Mock()
    factory.return_value.solve.return_value = routing.RouteResult("kernelagent", True, {})
    monkeypatch.setattr(routing, "AutoKernelRouter", factory)
    monkeypatch.setattr(routing, "load_dotenv", lambda: None)
    args = ["--problem", str(problem), "--test-paths", str(test)]

    assert routing.main([*args, "--config", "router.yaml", "--workers", "6"]) == 0
    factory.assert_called_once_with(config="router.yaml", test_code="assert True")

    assert routing.main([
        *args, "--target-platform", "musa", "--kernel-backend", "musa",
        "--no-ka-high-reasoning", "--no-router-high-reasoning", "--no-router-cache",
        "--no-fallback", "--run-timeout-s", "19", "--test-timeout-s", "41",
    ]) == 0
    options = factory.call_args.kwargs
    assert (options["target_platform"], options["kernel_backend"]) == ("musa", "musa")
    assert options["run_timeout_s"] == options["test_timeout_s"] == 19
    for name in ("ka_high_reasoning", "router_high_reasoning", "use_router_cache", "allow_fallback"):
        assert options[name] is False
    factory.return_value.solve.assert_called_with(problem)
