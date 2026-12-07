from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.providers import relay_provider


def test_relay_preserves_batch_order_explicit_reasoning_and_request_ids(monkeypatch):
    monkeypatch.setenv("LLM_RELAY_URL", "http://example.invalid")
    monkeypatch.setenv("LLM_RELAY_TIMEOUT_S", "19")
    monkeypatch.setattr(relay_provider.requests, "get", Mock())
    send = Mock(return_value=SimpleNamespace(
        status_code=200,
        json=lambda: [
            {"output": "first", "plugboard_request_id": "one"},
            {"output": "second", "plugboard_request_id": "two"},
        ],
    ))
    monkeypatch.setattr(relay_provider.requests, "post", send)

    provider = relay_provider.RelayProvider()
    messages = [{"role": "user", "content": "test"}]
    results = provider.get_multiple_responses(
        "fixture-model", messages, n=2, high_reasoning_effort=True,
        reasoning={"effort": "medium"}, text={"format": {"type": "text"}},
    )
    assert [(row.content, row.response_id) for row in results] == [
        ("first", "one"), ("second", "two"),
    ]
    assert send.call_args.kwargs["json"] == {
        "messages": messages, "model": "fixture-model", "temperature": 0.7,
        "max_tokens": 8192, "top_p": 1.0, "n": 2,
        "reasoning": {"effort": "medium"}, "text": {"format": {"type": "text"}},
    }
    assert send.call_args.kwargs["timeout"] == 19


def test_single_relay_request_reports_an_empty_reply(monkeypatch):
    monkeypatch.setattr(relay_provider.requests, "get", Mock())
    monkeypatch.setattr(relay_provider.requests, "post", Mock(return_value=SimpleNamespace(
        status_code=200, json=lambda: [],
    )))
    with pytest.raises(RuntimeError, match="no replies"):
        relay_provider.RelayProvider().get_response("fixture-model", [])


def test_relay_retries_an_unavailable_endpoint_after_a_cooldown(monkeypatch):
    clock = Mock(return_value=100.0)
    probe = Mock(side_effect=[relay_provider.requests.ConnectionError("offline"), object()])
    monkeypatch.setattr(relay_provider, "monotonic", clock)
    monkeypatch.setattr(relay_provider.requests, "get", probe)

    provider = relay_provider.RelayProvider()
    assert provider.is_available() is False
    clock.return_value = 104.0
    assert provider.is_available() is False
    assert probe.call_count == 1

    clock.return_value = 105.0
    assert provider.is_available() is True
    assert provider.is_available() is True
    assert probe.call_count == 2
