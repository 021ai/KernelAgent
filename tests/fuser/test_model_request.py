import io
import json
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

from utils.providers.openai_provider import OpenAIProvider
from zjlab_agent.fusion import model_request
from zjlab_agent.fusion.stages import extract
from zjlab_agent.fusion.subgraph_specs import merge_subgraphs, parse_subgraphs


def test_fusion_chat_sends_medium_reasoning_timeout_and_tracks_reply(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_WIRE_API", "chat_completions")
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("KERNELAGENT_OUTPUT_CAP", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    provider = OpenAIProvider()
    create = Mock(return_value=SimpleNamespace(
        id="chat_fixture",
        choices=[SimpleNamespace(message=SimpleNamespace(content="kernel"), finish_reason="stop")],
    ))
    provider.client.chat.completions = SimpleNamespace(create=create)
    deltas = []
    output = model_request.request_fusion(
        provider, "gpt-6.2-sol", "system", "user",
        timeout_s=23, events_path=tmp_path / "events.jsonl", extras={}, on_delta=deltas.append,
    )
    assert output == {"output_text": "kernel", "response_id": "chat_fixture", "error": None}
    assert deltas == ["kernel"]
    assert create.call_args.kwargs == {
        "model": "gpt-6.2-sol",
        "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
        "timeout": 23,
        "max_completion_tokens": 16000,
        "reasoning_effort": "medium",
    }


def test_fusion_keeps_responses_streaming_default(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_WIRE_API", raising=False)
    adapter = Mock()
    monkeypatch.setattr(model_request, "EventAdapter", adapter)
    model_request.request_fusion(
        SimpleNamespace(name="openai"), "gpt-5", "system", "user",
        timeout_s=11, events_path=tmp_path / "events.jsonl", extras={"store": False},
    )
    assert adapter.call_args.kwargs["timeout_s"] == 11
    adapter.return_value.stream.assert_called_once_with(
        system_prompt="system", user_prompt="user", extras={"store": False},
    )


def test_extraction_uses_shared_transport_and_preserves_subgraph_order(monkeypatch, tmp_path):
    archive = tmp_path / "result.tar.gz"
    source = b"def model(x): return x\n"
    with tarfile.open(archive, "w:gz") as package:
        info = tarfile.TarInfo("code.py")
        info.size = len(source)
        package.addfile(info, io.BytesIO(source))
    orch = Mock()
    orch.return_value.run.return_value = SimpleNamespace(
        winner_worker_id="winner", artifact_path=str(archive), reason="pass",
    )
    monkeypatch.setattr(extract, "Orchestrator", orch)
    item = {"ops": [{"op": "relu", "axis": 1}], "input_shape": [8], "count": 2}
    data = [item, {**item, "count": 3, "id": "ignored"}, {**item, "dtype": "float16", "id": "explicit"}]
    provider = Mock(name="relay")
    provider.name = "relay"
    provider.get_response.return_value = SimpleNamespace(
        content="```json\n" + json.dumps(data) + "\n```", response_id="fixture",
    )
    monkeypatch.setattr(extract, "get_model_provider", Mock(return_value=provider))
    problem = tmp_path / "problem.py"
    problem.write_text("def forward(x): return x\n")

    report, output = extract.extract_subgraphs_to_json(
        problem, "fixture-model", 1, 1, 12, 13, "musa", out_root=tmp_path / "runs",
    )
    records = json.loads(output.read_text())
    assert output.parent == report
    assert records[0]["count"] == 5 and records[0]["id"].startswith("sg_")
    assert records[1]["id"] == "explicit"
    assert merge_subgraphs(data)[0]["id"] == records[0]["id"]
    assert "id" not in item and item["count"] == 2
    assert parse_subgraphs("```json\n[]\n```\n```\n[1]\n```") == []
    request = provider.get_response.call_args
    assert request.args[0] == "fixture-model"
    assert [message["role"] for message in request.args[1]] == ["system", "user"]


def test_fusion_responses_uses_configured_provider_client(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_WIRE_API", "responses")
    monkeypatch.setenv("OPENAI_RESPONSES_STREAM", "0")
    create = Mock(return_value=SimpleNamespace(id="configured", output_text="candidate"))
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    provider = SimpleNamespace(name="openai", client=client)
    deltas = []
    path = tmp_path / "events.jsonl"

    result = model_request.request_fusion(
        provider, "fixture", "system", "user", timeout_s=43, events_path=path,
        extras={"reasoning": {"effort": "medium"}}, on_delta=deltas.append,
    )

    assert result == {"response_id": "configured", "output_text": "candidate", "error": None}
    assert deltas == ["candidate"]
    create.assert_called_once_with(
        model="fixture", timeout=43, reasoning={"effort": "medium"},
        input=[{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
    )
    assert path.is_file()
