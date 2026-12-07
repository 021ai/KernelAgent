from types import SimpleNamespace
from unittest.mock import Mock

from zjlab_agent.optimization.components.prescribing.bottleneck_analyzer import BottleneckAnalyzer
from zjlab_agent.performance.diagnose_prompt.metric_schema import COMPUTE_SOL_KEY


def test_diagnosis_accepts_flat_metrics_and_uses_generated_kernel_row(tmp_path):
    provider = Mock()
    provider.get_response.return_value = SimpleNamespace(
        content='[{"category":"compute","summary":"fixed"}]',
    )
    analyzer = BottleneckAnalyzer(provider, "mock-model", {"name": "test"}, logs_dir=tmp_path)
    flat = {COMPUTE_SOL_KEY: 75.0}
    generated = [{"at::relu": {COMPUTE_SOL_KEY: 10}, "application": flat}, flat]

    for index, profile in enumerate(generated):
        result = analyzer.analyze("kernel", profile, round_num=index)
        assert len(result) == 1 and result[0].category == "compute"
        assert "75.0%" in (tmp_path / f"round{index:03d}_bottleneck_prompt.txt").read_text()
        assert (tmp_path / f"round{index:03d}_bottleneck_response.txt").exists()


def test_knowledge_edges_keep_matching_counts_when_children_alias_the_node_list():
    from zjlab_agent.performance.database.base import OptNode, add_relation, walk_nodes

    parent = OptNode(0, "text", "parent")
    child = OptNode(1, "text", "child")
    add_relation(parent, iter([child]))
    add_relation(parent, parent.opt_children)

    assert parent.opt_children == [child, child]
    assert child.opt_parents == [parent, parent]
    assert list(walk_nodes([parent])) == [parent, child]


def test_bottleneck_parser_keeps_single_object_with_nested_causes():
    from zjlab_agent.performance.diagnose_prompt.judger_prompt import parse_bottleneck_response

    raw = '''Analysis [discussion]
    ```json
    {"category":"memory","summary":"output writes",
     "root_causes":[{"cause":"uncached loads","fixes":[{"fix":"tile"}]}],
     "recommended_fixes":[{"fix":"tile"},{"fix":"reuse"}]}
    ```
    '''
    result, = parse_bottleneck_response(raw)
    assert result.category == "memory"
    assert result.summary == "output writes"
    assert result.root_causes[0]["cause"] == "uncached loads"
    assert [fix["fix"] for fix in result.recommended_fixes] == ["tile", "reuse"]


def test_bottleneck_parser_keeps_valid_entries_from_mixed_reply():
    from zjlab_agent.performance.diagnose_prompt.judger_prompt import parse_bottleneck_response

    result, = parse_bottleneck_response(
        '[null, "draft", {"category": [], "root_causes": [null, {"cause": "latency", "fixes": [7]}]}]'
    )
    assert result.category == "underutilized"
    assert result.root_causes == [{"cause": "latency", "evidence": [], "fixes": []}]
    assert result.recommended_fixes == []


def test_rag_rebuild_preserves_previous_index_on_embedding_failure(monkeypatch):
    import pytest

    from zjlab_agent.optimization.components.prescribing.RAG_based_prescriber import RAGPrescriber
    from zjlab_agent.performance.database import base

    source = base.sample_directory()
    monkeypatch.setattr(RAGPrescriber, "_embed_query", lambda *_: [1.0, 0.0])
    prescriber = RAGPrescriber(source)
    original = prescriber.opt_hierarchy
    expected_node, expected_scores = prescriber.retrieve("initial")

    with monkeypatch.context() as patch:
        patch.setattr(prescriber, "_embed_query", Mock(side_effect=RuntimeError("embedding failed")))
        with pytest.raises(RuntimeError, match="embedding failed"):
            prescriber._initialize_database(source)

    assert prescriber.opt_hierarchy is original
    assert prescriber.retrieve("after failure") == (expected_node, expected_scores)
    prescriber._initialize_database(source)
    node, scores = prescriber.retrieve("after rebuild")
    assert node.opt_desc == expected_node.opt_desc
    assert len(scores) == len(expected_scores)


def test_roofline_records_keep_their_schema_and_copy_warning_lists():
    from dataclasses import asdict
    from zjlab_agent.platform.interfaces import RooflineResult as DefaultResult
    from zjlab_agent.performance.roofline.ncu_roofline import RooflineResult as MeasuredResult
    from zjlab_agent.performance.roofline.result_record import cached_roofline_fields

    measured = MeasuredResult(75.0, 50.0, 75.0, False, 25.0, "compute", True, ["example"])
    defaults = DefaultResult(warnings=["default"])
    for result in (measured, defaults):
        exported = result.to_dict()
        assert list(exported.items()) == list(asdict(result).items())
        exported["warnings"].clear()
        assert result.warnings

    assert cached_roofline_fields(measured) == {
        "efficiency_pct": 75.0, "compute_sol_pct": 75.0,
        "memory_sol_pct": 50.0, "bottleneck": "compute",
    }


def test_unmeasured_roofline_defaults_keep_dry_run_stop_policy():
    from zjlab_agent.platform.interfaces import RooflineAnalyzerBase
    from zjlab_agent.platform.noop import NoOpRooflineAnalyzer

    fallback = RooflineAnalyzerBase()
    dry_run = NoOpRooflineAnalyzer()
    first = fallback.analyze({})
    first.warnings.append("only this result")
    second = dry_run.analyze({})
    assert second.warnings == []
    assert fallback.should_stop(second) == (False, "")
    assert dry_run.should_stop(second) == (True, "noop roofline — always stop")


def test_unavailable_diagnosis_keeps_dry_run_logging_and_empty_results(caplog):
    import logging

    from zjlab_agent.platform.interfaces import BottleneckAnalyzerBase
    from zjlab_agent.platform.noop import NoOpBottleneckAnalyzer

    base = BottleneckAnalyzerBase()
    noop = NoOpBottleneckAnalyzer()
    assert base.roofline.should_stop(base.roofline.analyze({})) == (False, "")
    assert base.analyze("kernel", {}) == []
    with caplog.at_level(logging.INFO, logger="zjlab_agent.platform.noop"):
        assert noop.analyze("kernel", {}, round_num=2) == []
    assert "[noop] Skipping bottleneck analysis — returning []" in caplog.messages


def test_platform_roofline_reset_loads_no_analyzer_before_first_sample(monkeypatch):
    from zjlab_agent.performance.roofline import ncu_roofline
    from zjlab_agent.platform.diagnostics import UtilizationRooflineAnalyzer

    analyzer = Mock()
    factory = Mock(return_value=analyzer)
    monkeypatch.setattr(ncu_roofline, "RooflineAnalyzer", factory)

    diagnostic = UtilizationRooflineAnalyzer()
    diagnostic.reset_history()
    factory.assert_not_called()
    metrics = {COMPUTE_SOL_KEY: 73.0}
    assert diagnostic.analyze(metrics) is analyzer.analyze.return_value
    assert diagnostic.should_stop(analyzer.analyze.return_value) is analyzer.should_stop.return_value
    diagnostic.reset_history()
    factory.assert_called_once()
    analyzer.analyze.assert_called_once_with(metrics)
    analyzer.reset_history.assert_called_once()


def test_platform_rag_renders_supplied_node_without_loading_index(monkeypatch):
    from zjlab_agent.optimization.components.prescribing import knowledge_retrieval
    from zjlab_agent.performance.database.base import OptNode, add_relation
    from zjlab_agent.platform.diagnostics import OptimizationRAGPrescriber

    factory = Mock(side_effect=AssertionError("rendering must not initialize embeddings"))
    monkeypatch.setattr(knowledge_retrieval, "RAGPrescriber", factory)
    node = OptNode(2, "text", "A technique")
    add_relation(node, (OptNode(3, "triton", "example source"),))
    prescriber = OptimizationRAGPrescriber()
    assert prescriber.build_context(node) == (
        "## Optimization Technique\n\nA technique\n\n---\n\n## Code Examples\n\nexample source"
    )
    factory.assert_not_called()


def test_rag_top_result_retains_index_order_for_equal_scores(tmp_path, monkeypatch):
    import numpy as np

    from zjlab_agent.optimization.components.prescribing.knowledge_retrieval import (
        KnowledgeIndex,
        RAGPrescriber,
    )
    from zjlab_agent.performance.database.base import OptHierarchy, OptNode

    prescriber = RAGPrescriber(tmp_path / "absent")
    monkeypatch.setattr(prescriber, "_embed_query", lambda _: [1.0, 0.0])
    lower, first, second = [OptNode(1, "text", description) for description in ("low", "first", "second")]
    prescriber._index = KnowledgeIndex(OptHierarchy(), {
        lower: (np.array([0.0, 1.0]), 1.0),
        first: (np.array([1.0, 0.0]), 1.0),
        second: (np.array([2.0, 0.0]), 2.0),
    })
    selected, scores = prescriber.retrieve("tie")
    assert selected is first
    assert list(scores.items()) == [(lower, 0.0), (first, 1.0), (second, 1.0)]
