import logging
from types import SimpleNamespace
from unittest.mock import Mock

from utils.providers import anthropic_provider, env_config


def test_anthropic_keeps_single_turn_and_batch_temperature_contract(monkeypatch):
    client = Mock()
    client.messages.create.side_effect = [
        SimpleNamespace(content=[SimpleNamespace(text="one")]),
        SimpleNamespace(content=[SimpleNamespace(type="thinking"), SimpleNamespace(text="two")]),
    ]
    monkeypatch.setattr(anthropic_provider, "Anthropic", Mock(return_value=client))
    monkeypatch.setattr(anthropic_provider, "ANTHROPIC_AVAILABLE", True)
    monkeypatch.setattr(anthropic_provider, "configure_proxy_environment", Mock(return_value=None))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")
    provider = anthropic_provider.AnthropicProvider()
    result = provider.get_multiple_responses(
        "fixture-model",
        [{"role": "system", "content": "previous"}, {"role": "user", "content": "last"}],
        n=2, temperature=0.2,
    )
    assert [row.content for row in result] == ["one", "two"]
    assert [round(call.kwargs["temperature"], 2) for call in client.messages.create.call_args_list] == [0.2, 0.3]
    assert all(call.kwargs["messages"] == [{"role": "user", "content": "last"}]
               for call in client.messages.create.call_args_list)


def test_provider_proxy_discovery_keeps_precedence_without_logging_credentials(monkeypatch, caplog):
    monkeypatch.setattr(env_config.shutil, "which", Mock(return_value="/mock/with-proxy"))
    run = Mock(return_value=SimpleNamespace(
        returncode=0,
        stdout="HTTP_PROXY=http://local.example\nHTTPS_PROXY=https://user:fixture@proxy.example\nIGNORED=1\n",
    ))
    monkeypatch.setattr(env_config.subprocess, "run", run)
    monkeypatch.setenv("HTTP_PROXY", "old")
    for name in ("HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    with caplog.at_level(logging.INFO):
        previous = env_config.configure_proxy_environment()
    assert previous == {"HTTP_PROXY": "old", "HTTPS_PROXY": None, "http_proxy": None, "https_proxy": None}
    assert env_config.os.environ["HTTP_PROXY"] == "https://user:fixture@proxy.example"
    assert "fixture" not in caplog.text
    run.assert_called_once_with(["/mock/with-proxy", "env"], capture_output=True, text=True, timeout=10)
