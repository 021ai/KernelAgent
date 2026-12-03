"""A3: the reflexion request must use the worker's resolved output budget.

A reasoning model spends most of the completion on ``reasoning_tokens`` before
emitting any content.  The hardcoded ``max_tokens=2048`` was consumed entirely by
reasoning, so every reflexion came back empty: ``generation_status="failed"``,
``lessons=[]``, ``try_patterns=[]``, ``avoid_patterns=[]``.
"""
import json
from types import SimpleNamespace
from unittest.mock import Mock

from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationAttempt, OptimizationOrchestrator,
)

REPLY = json.dumps({
    "reasoning": "The tile was too small for the reduction axis.",
    "lessons": ["Widen BLOCK_K before touching num_warps."],
    "try_patterns": ["BLOCK_K=128"],
    "avoid_patterns": ["BLOCK_K=16"],
    "claims": [{
        "text": "BLOCK_K=128 improves the reduction", "claim_type": "performance_recommendation",
        "predicate": "candidate_improves_parent", "conditions": {},
    }],
})


def _orchestrator(tmp_path, *, output_cap, replies):
    orchestrator = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    orchestrator.logger = Mock()
    orchestrator.prompt_manager = Mock()
    orchestrator.prompt_manager.render_reflexion_prompt.return_value = "reflect"
    orchestrator.provider = Mock()
    orchestrator.provider.get_response.side_effect = [
        SimpleNamespace(content=text) for text in replies
    ]
    orchestrator.model = "test-model"
    orchestrator.artifact_dir = tmp_path
    orchestrator.verification_worker = SimpleNamespace(output_cap=output_cap)
    return orchestrator


def _attempt():
    return OptimizationAttempt(
        round_num=1, passed_verification=True, is_improvement=True,
        time_before_ms=1.0, time_after_ms=0.8,
    )


def test_reflexion_uses_the_worker_output_cap(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=24576, replies=[REPLY])
    orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_args.kwargs["max_tokens"] == 24576


def test_reflexion_cap_follows_a_smaller_worker_budget(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=8192, replies=[REPLY])
    orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_args.kwargs["max_tokens"] == 8192


def test_reflexion_falls_back_to_24576_without_a_worker_cap(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=24576, replies=[REPLY])
    orchestrator.verification_worker = SimpleNamespace()
    orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_args.kwargs["max_tokens"] == 24576


def test_empty_reflexion_reply_is_retried_once(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=24576, replies=["", REPLY])
    reflection = orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_count == 2
    assert reflection.lessons == ["Widen BLOCK_K before touching num_warps."]
    assert reflection.try_patterns == ["BLOCK_K=128"]
    assert len(reflection.claims) == 1


def test_whitespace_only_reply_counts_as_empty(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=24576, replies=["   \n", REPLY])
    reflection = orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_count == 2
    assert reflection.lessons


def test_two_empty_replies_fall_back_without_a_third_request(tmp_path):
    orchestrator = _orchestrator(tmp_path, output_cap=24576, replies=["", "  "])
    reflection = orchestrator._generate_reflexion(_attempt())
    assert orchestrator.provider.get_response.call_count == 2
    assert reflection.generation_status == "failed"
    assert reflection.generation_error == "invalid_or_missing_response"
    assert reflection.lessons == []