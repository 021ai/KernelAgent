from types import SimpleNamespace

import pytest

from utils.providers.openai_provider import OpenAIProvider
from utils.providers.openai_base import normalize_reasoning_effort


class _FakeResponses:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="resp_test",
            model=kwargs["model"],
            output_text="OK",
            usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 3}),
        )


def test_responses_api_uses_configured_low_reasoning(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_WIRE_API", "responses")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    provider = OpenAIProvider()
    fake = _FakeResponses()
    provider.client.responses = fake

    response = provider.get_response(
        "gpt-5.6-sol",
        [{"role": "user", "content": "Reply OK"}],
        max_tokens=128,
        high_reasoning_effort=True,
    )

    assert response.content == "OK"
    assert response.response_id == "resp_test"
    assert response.usage == {"total_tokens": 3}
    assert fake.calls[0]["reasoning"] == {"effort": "low"}
    assert fake.calls[0]["store"] is False
    assert fake.calls[0]["max_output_tokens"] == 128


def test_responses_multiple_requests_are_sequential(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_WIRE_API", "responses")
    provider = OpenAIProvider()
    fake = _FakeResponses()
    provider.client.responses = fake

    responses = provider.get_multiple_responses(
        "gpt-5.6-sol", [{"role": "user", "content": "Reply OK"}], n=2
    )

    assert len(responses) == 2
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    "effort", ["none", "low", "medium", "high", "xhigh", "max"]
)
def test_gpt56_supports_all_official_reasoning_efforts(monkeypatch, effort):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_WIRE_API", "responses")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", effort)
    provider = OpenAIProvider()
    fake = _FakeResponses()
    provider.client.responses = fake

    provider.get_response(
        "gpt-5.6-sol", [{"role": "user", "content": "Reply OK"}]
    )
    assert fake.calls[0]["reasoning"] == {"effort": effort}


@pytest.mark.parametrize(
    ("localized", "expected"),
    [("低", "low"), ("中", "medium"), ("高", "high"), ("极高", "xhigh")],
)
def test_reasoning_effort_chinese_aliases(localized, expected):
    assert normalize_reasoning_effort(localized) == expected


def test_invalid_reasoning_effort_is_rejected():
    with pytest.raises(ValueError, match="Unsupported OpenAI reasoning effort"):
        normalize_reasoning_effort("extreme")


@pytest.mark.parametrize("wire_api", ["chat_completions", "responses"])
def test_gpt62_sol_uses_medium_for_existing_agent_requests(monkeypatch, wire_api):
    from utils.providers.models import get_available_models, get_model_provider

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("OPENAI_WIRE_API", wire_api)
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    monkeypatch.setattr("utils.providers.models._provider_instances", {})
    assert any(model.name == "gpt-6.2-sol" for model in get_available_models())
    provider = get_model_provider("gpt-6.2-sol")
    assert str(provider.client.base_url) == "https://gateway.example/v1/"

    if wire_api == "responses":
        fake = _FakeResponses()
        provider.client.responses = fake
        effort_key, effort, tokens_key = "reasoning", {"effort": "medium"}, "max_output_tokens"
    else:
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            choice = SimpleNamespace(message=SimpleNamespace(content="OK"))
            return SimpleNamespace(choices=[choice])

        fake = SimpleNamespace(calls=calls, create=create)
        provider.client.chat.completions = fake
        effort_key, effort, tokens_key = "reasoning_effort", "medium", "max_completion_tokens"

    result = provider.get_response(
        "gpt-6.2-sol",
        [{"role": "user", "content": "Reply OK"}],
        max_tokens=12000,
        temperature=0.7,
        high_reasoning_effort=True,
    )

    assert result.content == "OK"
    assert fake.calls[0][effort_key] == effort
    assert fake.calls[0][tokens_key] == 12000
    assert "temperature" not in fake.calls[0]
    assert "max_tokens" not in fake.calls[0]


@pytest.mark.parametrize("wire_api", ["chat_completions", "responses"])
def test_gpt62_sol_rejects_none_reasoning_before_sending(monkeypatch, wire_api):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_WIRE_API", wire_api)
    with pytest.raises(ValueError, match="requires reasoning effort"):
        OpenAIProvider().get_response(
            "gpt-6.2-sol", [{"role": "user", "content": "Reply OK"}],
            reasoning_effort="none",
        )


def test_cached_client_follows_each_runs_credentials_and_endpoint(monkeypatch):
    from utils.providers import models, openai_base
    from zjlab_agent.cli.run_credentials import credential_environment

    calls = []
    monkeypatch.setattr(models, "_provider_instances", {})
    monkeypatch.setattr(openai_base, "configure_proxy_environment", lambda: None)
    monkeypatch.setattr(openai_base, "OPENAI_AVAILABLE", True)
    monkeypatch.setattr(
        openai_base, "OpenAI",
        lambda **options: calls.append(options) or SimpleNamespace(**options),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-baseline")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://first.example/v1")
    baseline = models.get_model_provider("gpt-6.2-sol")
    assert models.get_model_provider("gpt-6.2-sol") is baseline

    with credential_environment("OPENAI_API_KEY", "fixture-override"):
        override = models.get_model_provider("gpt-6.2-sol")
        assert override is not baseline
        assert override.client.api_key == "fixture-override"
        assert models.get_model_provider("gpt-6.2-sol") is override

    monkeypatch.setenv("OPENAI_BASE_URL", "https://second.example/v1")
    current = models.get_model_provider("gpt-6.2-sol")
    assert current.client.api_key == "fixture-baseline"
    assert current.client.base_url == "https://second.example/v1"
    assert len(calls) == 3


def test_model_lookup_reflects_updates_to_the_current_catalog(monkeypatch):
    from utils.providers import models
    from utils.providers.model_config import ModelConfig

    choices = [ModelConfig("first", [OpenAIProvider])]
    monkeypatch.setattr(models, "get_available_models", lambda: choices)
    assert list(models._get_model_name_to_config()) == ["first"]

    choices[:] = [ModelConfig("second", [OpenAIProvider])]
    assert list(models._get_model_name_to_config()) == ["second"]


def test_model_preference_preserves_fallback_order_and_reports_allowed_providers():
    from utils.providers import AnthropicProvider, RelayProvider
    from utils.providers.model_config import ModelConfig

    config = ModelConfig("fixture", [RelayProvider, OpenAIProvider])
    assert config.ordered_providers() == [RelayProvider, OpenAIProvider]
    assert config.ordered_providers(OpenAIProvider) == [OpenAIProvider]
    with pytest.raises(ValueError, match="Allowed providers: \\['RelayProvider', 'OpenAIProvider'\\]"):
        config.ordered_providers(AnthropicProvider)
