"""Regression coverage for shared UI catalog and server settings."""

import sys
from unittest.mock import Mock

from zjlab_agent.cli import app_launcher
from zjlab_agent.cli.problem_catalog import discover_kernelbench, working_directory_roots


def test_catalog_keeps_first_label_and_skips_level_four(tmp_path):
    first, second, missing = working_directory_roots(tmp_path / "workspace")
    level1 = first / "level1"
    level1.mkdir(parents=True)
    for name in ("b.py", "a.py", "ignored.txt"):
        (level1 / name).touch()
    level4 = first / "level4"
    level4.mkdir()
    (level4 / "ignored.py").touch()
    level2 = second / "level2"
    level2.mkdir(parents=True)
    (level2 / "alias.py").symlink_to(level1 / "a.py")
    (level2 / "other.py").touch()

    assert discover_kernelbench((missing, first, second)) == [
        ("level1/a.py", str(level1 / "a.py")),
        ("level1/b.py", str(level1 / "b.py")),
        ("level2/other.py", str(level2 / "other.py")),
    ]


def test_ui_local_launch_uses_parsed_host_and_port(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ui", "--host", "0.0.0.0", "--port", "8123"])
    monkeypatch.setattr(app_launcher, "_META_CERTIFICATE", tmp_path / "missing.pem")
    address = app_launcher.parse_ui_address("UI", 8085)
    app = Mock()

    app_launcher.launch_ui(app, address.host, address.port)

    app.launch.assert_called_once_with(
        server_name="0.0.0.0", server_port=8123, share=False,
        show_error=True, inbrowser=True,
    )


def test_ui_https_launch_uses_certificate_and_theme(tmp_path, monkeypatch):
    certificate = tmp_path / "server.pem"
    certificate.touch()
    monkeypatch.setattr(sys, "argv", ["ui"])
    monkeypatch.setattr(app_launcher, "_META_CERTIFICATE", certificate)
    monkeypatch.setattr(app_launcher.os, "uname", lambda: ("", "devserver"))
    address = app_launcher.parse_ui_address("UI", 8086)
    app = Mock()
    theme = object()

    app_launcher.launch_ui(app, address.host, address.port, theme=theme)

    app.launch.assert_called_once_with(
        server_name="devserver", server_port=8086, share=False, show_error=True,
        inbrowser=False, ssl_keyfile=str(certificate), ssl_certfile=str(certificate),
        ssl_verify=False, theme=theme,
    )


def test_console_credentials_do_not_escape_to_another_run(monkeypatch):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import pytest

    from zjlab_agent.cli.run_credentials import credential_environment

    variable = "OPENAI_API_KEY"
    monkeypatch.setenv(variable, "configured")
    first_entered, second_started = Event(), Event()

    def failing_run():
        with pytest.raises(RuntimeError, match="run failed"):
            with credential_environment(variable, " temporary ") as effective:
                assert effective == os.environ[variable] == "temporary"
                first_entered.set()
                assert second_started.wait(timeout=5)
                raise RuntimeError("run failed")

    def following_run():
        assert first_entered.wait(timeout=5)
        second_started.set()
        with credential_environment(variable, None) as effective:
            return effective, os.environ[variable]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(failing_run)
        second = pool.submit(following_run)
        first.result(timeout=10)
        assert second.result(timeout=10) == ("configured", "configured")
    assert os.environ[variable] == "configured"


def test_model_catalog_lists_builtin_providers_without_initializing_clients(monkeypatch):
    from utils.providers import GrokProvider, OpenAIProvider, RelayProvider
    from utils.providers.model_config import ModelConfig
    from zjlab_agent.cli.model_selection import ModelCatalog, provider_key_variable

    monkeypatch.setattr(OpenAIProvider, "__init__", Mock(side_effect=AssertionError))
    catalog = ModelCatalog([
        ModelConfig("claude-sonnet-4-5-20250929", [RelayProvider, OpenAIProvider], "long label"),
        ModelConfig("grok-4.6", [GrokProvider], "Grok"),
    ])
    assert catalog.models(descriptions=True)[0] == ("Claude Sonnet 4.5", "claude-sonnet-4-5-20250929")
    assert catalog.providers("claude-sonnet-4-5-20250929") == [
        ("relay", "RelayProvider"), ("openai", "OpenAIProvider"),
    ]
    assert catalog.provider("GrokProvider") is GrokProvider
    assert provider_key_variable("GrokProvider") == "OPENAI_API_KEY"


def test_compile_preview_accepts_group_norm_without_gn_alias(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from zjlab_agent.cli import compile_preview

    problem = tmp_path / "problem.py"
    problem.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = torch.nn.Conv2d(3, 4, 3)\n"
        "        self.group_norm = torch.nn.GroupNorm(2, 4)\n"
        "    def forward(self, x):\n"
        "        return self.group_norm(torch.tanh(self.conv(x)))\n"
        "def get_inputs(): return [torch.ones(1, 3, 6, 6)]\n"
        "def get_init_inputs(): return []\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        compile_preview, "get_platform", lambda _: SimpleNamespace(name="cuda", device_string="cpu"),
    )
    monkeypatch.setattr(compile_preview, "format_subgraphs", lambda groups: groups)

    conv, norm = compile_preview.render_compile_preview(problem, strict=False, target_platform="cuda")
    assert conv["id"] == "conv2d_tanh"
    assert conv["input_shape"] == [1, 3, 6, 6]
    assert conv["output_shape"] == norm["input_shape"] == norm["output_shape"] == [1, 4, 4, 4]
    assert norm["ops"][0]["num_groups"] == 2


def test_optimization_progress_reads_appended_unicode_and_rewrites_worker_round(tmp_path):
    from zjlab_agent.cli.optimization_progress import LogCapture, OptimizationProgress

    worker = tmp_path / "workers" / "w2" / "r1" / "logs" / "worker.log"
    worker.parent.mkdir(parents=True)
    worker.write_text("12:01:01 — ROUND 1/1\n", encoding="utf-8")

    capture = LogCapture()
    capture.metadata["log_dir"] = str(tmp_path)
    capture.write("12:01:01 ROUND 2/3\n12:01:01 [1] Generating optimized kernel\n")
    progress = OptimizationProgress(capture)
    progress.poll()
    assert progress.status() == "**Optimizing…** Round 2/3 (generating)"

    capture.write("12:01:02 [1] Early termination: 完成\n")
    capture.flush()
    assert "ROUND 2/3" in capture.getvalue()
    with worker.open("a", encoding="utf-8") as stream:
        stream.write("12:01:02 [1] Early termination: 完成\n")
    progress.poll()
    progress.poll()

    output = progress.output("done", "kernel", "download", round_html="html")
    assert output[2].count("Early stop: 完成") == 1
    assert output[5] == "\n[12:01:01] === Round 2/3 ===\n[12:01:02]   Early stop: 完成"
    assert output[-2:] == ("download", "html")


def test_optimization_progress_completes_manager_and_worker_log_fragments(tmp_path):
    from zjlab_agent.cli.optimization_progress import LogCapture, OptimizationProgress

    first = tmp_path / "workers" / "w1" / "r1" / "logs" / "worker.log"
    second = first.parent / "auxiliary.log"
    first.parent.mkdir(parents=True)
    first.write_text("12:00:01 [1] Verifying ", encoding="utf-8")
    second.write_text("12:00:02 [1] Early termination: ", encoding="utf-8")
    capture = LogCapture()
    capture.metadata["log_dir"] = str(tmp_path)
    capture.write("12:00:00 ROU")
    progress = OptimizationProgress(capture)
    progress.poll()
    assert progress.status() == "**Optimizing…**"

    capture.write("ND 2/3\n12:00:03 [1] Early termination: 完成")
    with first.open("a", encoding="utf-8") as stream:
        stream.write("correctness\n")
    with second.open("a", encoding="utf-8") as stream:
        stream.write("worker finished")
    progress.poll()
    partial = progress.output("running", "", None)
    assert progress.status() == "**Optimizing…** Round 2/3"
    assert "Verifying correctness" in partial[4]
    assert "Early stop" not in partial[2] + partial[4]

    progress.poll(final=True)
    finished = progress.output("done", "", None)
    assert finished[2].count("Early stop: 完成") == 1
    assert finished[4].count("Early stop: worker finished") == 1
    assert finished[4].count("Verifying correctness") == 1


def test_fusion_comparison_uses_selected_platform_for_extraction(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    if "gradio" not in sys.modules and importlib.util.find_spec("gradio") is None:
        monkeypatch.setitem(sys.modules, "gradio", ModuleType("gradio"))
    from zjlab_agent.cli import fusion_ui

    ui = fusion_ui.FuserAgentUI.__new__(fusion_ui.FuserAgentUI)
    json_path = tmp_path / "subgraphs.json"
    json_path.write_text("[]")
    extract = Mock(return_value=(tmp_path, json_path))
    compare = Mock(return_value="compiled")
    monkeypatch.setattr(fusion_ui, "extract_subgraphs_to_json", extract)
    monkeypatch.setattr(ui, "_compute_torchcompile_subgraphs", compare)

    problem = tmp_path / "problem.py"
    assert ui.comparison_views(str(problem), "model", 5, 3, 60, 120, "musa", True) == (
        fusion_ui.format_subgraphs([]), "compiled",
    )
    extract.assert_called_once_with(
        problem_path=problem, model_name="model", workers=2, max_iters=1,
        llm_timeout_s=60, run_timeout_s=120, target_platform="musa",
    )
    compare.assert_called_once_with(problem, strict=True, target_platform="musa")


def test_optimization_stream_reports_background_result_and_error():
    from zjlab_agent.cli.optimization_progress import LogCapture, stream_optimization

    capture = LogCapture()

    def run():
        capture.write("12:01:02 [1] Early termination: completed\n")
        return "done", "kernel", "raw fallback", "download", "rounds"

    final = list(stream_optimization(run, capture, 1))[-1]
    assert final[:3] == ("done", "kernel", "[12:01:02]   Early stop: completed")
    assert final[-2:] == ("download", "rounds")

    def fail():
        raise RuntimeError("worker failed")

    final = list(stream_optimization(fail, LogCapture(), 1))[-1]
    assert final[0].startswith("## Error")
    assert "RuntimeError: worker failed" in final[0]


def test_fusion_download_keeps_previous_archive_after_interrupted_write(tmp_path, monkeypatch):
    import io
    import tarfile
    from zipfile import ZipFile

    import pytest

    from zjlab_agent.artifacts import files

    source, target = tmp_path / "winner.tar.gz", tmp_path / "winner.zip"
    with tarfile.open(source, "w:gz") as archive:
        member = tarfile.TarInfo("code.py")
        member.size = 3
        archive.addfile(member, io.BytesIO(b"new"))
    with ZipFile(target, "w") as archive:
        archive.writestr("code.py", b"previous")

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(files.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="interrupted"):
        files.zip_from_tar(source, target)
    with ZipFile(target) as archive:
        assert archive.read("code.py") == b"previous"
    assert set(tmp_path.iterdir()) == {source, target}


def test_round_preview_keeps_kernel_source_as_visible_text():
    from html import unescape

    from zjlab_agent.cli.optimization_report import render_round_winners

    source = "value = x < limit and flag & mask"
    page = render_round_winners({2: {"program_id": "round<2>", "time_ms": 1, "kernel_code": source}})
    assert "<details open>" in page
    assert "round&lt;2&gt;" in page
    preview = page.split("<pre><code>", 1)[1].split("</code></pre>", 1)[0]
    assert "<" not in preview and "&amp;" in preview
    assert unescape(preview) == source


def test_parallel_manager_logs_and_live_capture_stay_with_their_sessions(tmp_path):
    from zjlab_agent.cli.optimization_progress import LogCapture
    from zjlab_agent.optimization.search_session import OptimizationManager

    first = OptimizationManager.__new__(OptimizationManager)
    second = OptimizationManager.__new__(OptimizationManager)
    first.log_dir, second.log_dir = tmp_path / "first", tmp_path / "second"
    first_capture, second_capture = LogCapture(), LogCapture()
    first_log = first._setup_logging(first_capture)
    second_log = second._setup_logging(second_capture)
    first_log.info("first session 数据")
    second_log.info("second session")
    first_log.warning("first still active")

    first_text = (first.log_dir / "manager.log").read_text(encoding="utf-8")
    second_text = (second.log_dir / "manager.log").read_text(encoding="utf-8")
    assert "OptimizationManager - INFO - first session 数据" in first_text
    assert "first still active" in first_text and "second session" not in first_text
    assert "second session" in second_text and "first" not in second_text
    assert "first session 数据" in first_capture.getvalue()
    assert "second session" not in first_capture.getvalue()
    assert "second session" in second_capture.getvalue()
    assert "first" not in second_capture.getvalue()


def test_triton_example_replays_in_a_separate_workspace(tmp_path, monkeypatch, capfd):
    from zjlab_agent.cli import example_runner

    monkeypatch.chdir(tmp_path)
    for filename in ("kernel.py", "final_test.py"):
        (tmp_path / filename).write_text("caller file", encoding="utf-8")
    session = tmp_path / "generated"
    session.mkdir()
    (session / "test.py").write_text(
        "from kernel import value\nassert value == 42\nprint('fixture replay passed')\n",
        encoding="utf-8",
    )

    finished = []

    class DemoAgent:
        def generate_kernel(self, problem_description, test_code=None):
            assert (problem_description, test_code) == ("demo source", None)
            return {
                "success": True, "worker_id": 1, "rounds": 2, "kernel_code": "value = 42\n",
                "session_dir": str(session),
            }

        def cleanup(self):
            finished.append(True)

    monkeypatch.setattr(example_runner, "KernelGenerationAgent", DemoAgent)
    monkeypatch.setattr(example_runner, "load_dotenv", lambda: None)
    output = tmp_path / "saved_kernel.py"
    example_runner.run_triton_example(
        "demo source", title="Demo", details=(), label="Demo", output_file=output,
    )
    assert output.read_text() == "value = 42\n"
    assert "fixture replay passed" in capfd.readouterr().out
    assert finished == [True]
    for filename in ("kernel.py", "final_test.py"):
        assert (tmp_path / filename).read_text() == "caller file"


def test_console_custom_problem_paths_do_not_collide_and_reload(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from zjlab_agent.cli import problem_sources

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(problem_sources, "time", SimpleNamespace(time=lambda: 10.25))
    first = problem_sources.prepare_pipeline_problem("import torch\nvalue = 1", "unused")
    second = problem_sources.prepare_pipeline_problem("import torch\nvalue = 2", "unused")
    assert first != second
    assert first.name == "problem_10250.py"
    assert second.name.startswith("problem_10250_")
    selections = {"first": first}
    assert problem_sources.read_problem_descriptor(selections, "first") == "import torch\nvalue = 1"
    assert second.read_text() == "import torch\nvalue = 2"
    first.write_text("import torch\nvalue = 3")
    assert problem_sources.read_problem_descriptor(selections, "first") == "import torch\nvalue = 3"


def test_shared_provider_dropdown_keeps_consumer_empty_selection_policy(monkeypatch):
    from utils.providers import AnthropicProvider, OpenAIProvider
    from utils.providers.model_config import ModelConfig
    from zjlab_agent.cli.model_selection import ModelCatalog, credential_input_update, provider_dropdown_update

    def fail_to_construct(self):
        raise AssertionError("rendering provider choices must leave SDK construction lazy")

    monkeypatch.setattr(OpenAIProvider, "__init__", fail_to_construct)
    monkeypatch.setattr(AnthropicProvider, "__init__", fail_to_construct)
    catalog = ModelCatalog([ModelConfig("fixture", [AnthropicProvider, OpenAIProvider])])
    assert provider_dropdown_update(catalog, "fixture") == {
        "choices": [("anthropic", "AnthropicProvider"), ("openai", "OpenAIProvider")],
        "value": "AnthropicProvider",
    }
    assert provider_dropdown_update(catalog, None) == {"choices": [], "value": None}
    assert provider_dropdown_update(catalog, None, clear_missing_model=False) == {}
    assert provider_dropdown_update(catalog, "missing", missing_value="") == {"choices": [], "value": ""}
    assert "OPENAI_API_KEY" in credential_input_update("GrokProvider")["placeholder"]
    assert "ANTHROPIC_API_KEY" in credential_input_update("AnthropicProvider")["placeholder"]
