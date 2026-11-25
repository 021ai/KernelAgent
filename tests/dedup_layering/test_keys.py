"""Unit tests 1 & 2: three-level keys, relation classification, cross-run dedup."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.dedup_layering.keys import (
    DedupKeys,
    DedupRepo,
    FLAG_NO_GRAPH,
    FLAG_NO_MECHANISM,
    FLAG_NO_TEXT,
    LEVEL_DISTINCT,
    LEVEL_EXACT,
    LEVEL_NEAR_TEXT,
    LEVEL_SUBSTRUCTURE,
    classify_dup_relation,
    compute_dedup_keys,
    resolve_duplicates,
)


class _Entry:
    def __init__(self, mechanism: str):
        self._mechanism = mechanism

    def mechanism_dedup_key(self) -> str:
        return f"mk-{self._mechanism}"


def _graph(digest: str) -> dict:
    return {"graph_digest": digest, "graph_nodes": [], "graph_tensor_specs": {}}


def test_three_level_keys_and_relation():
    # Mechanism key reuses the M2.1 entry key; structure = graph digest;
    # text = normalized fingerprint.
    sample_a = {
        "entry": _Entry("tile-swizzle"),
        "graph": _graph("g-1"),
        "text": "Use larger tiles for the K reduction",
    }
    keys_a = compute_dedup_keys(sample_a)
    assert keys_a.mechanism == "mk-tile-swizzle"
    assert keys_a.structure == "g-1"
    assert keys_a.text
    assert keys_a.flags == frozenset()

    # Missing keys are flagged, never silent empty strings.
    bare = compute_dedup_keys({})
    assert bare.mechanism == "" and bare.structure == "" and bare.text == ""
    assert bare.flags == frozenset(
        {FLAG_NO_MECHANISM, FLAG_NO_GRAPH, FLAG_NO_TEXT})

    # exact: same structure digest.
    keys_b = compute_dedup_keys({"graph": _graph("g-1"), "text": "other text"})
    relation = classify_dup_relation(keys_a, keys_b)
    assert relation.level == LEVEL_EXACT
    assert relation.method == "same_graph"

    # substructure: contained_region fires (injected repo, one direction).
    class _Sig:
        pass

    sig_a, sig_b = _Sig(), _Sig()
    ka = DedupKeys(structure="g-a", graph=_graph("g-a"), signature=sig_a)
    kb = DedupKeys(structure="g-b", graph=_graph("g-b"), signature=sig_b)
    repo = DedupRepo(
        same_graph=lambda l, r: False,
        contained_region=lambda s, t: {"source_nodes": [1]} if s is sig_a else {},
    )
    relation = classify_dup_relation(ka, kb, repo=repo)
    assert relation.level == LEVEL_SUBSTRUCTURE
    assert relation.method == "contained_region"
    assert relation.evidence["direction"] == "a_in_b"

    # near_text: no structure on either side, same idea (Jaccard semantics).
    kt_a = DedupKeys(text="t", raw_text="increase tile size to 128 for matmul")
    kt_b = DedupKeys(text="u", raw_text="increase tile size to 128 for matmul")
    repo = DedupRepo(same_idea=lambda a, b: True)
    relation = classify_dup_relation(kt_a, kt_b, repo=repo)
    assert relation.level == LEVEL_NEAR_TEXT
    assert relation.method == "jaccard"

    # distinct: unrelated pair.
    relation = classify_dup_relation(kt_a, DedupKeys(text="v", raw_text="x"),
                                     repo=DedupRepo(same_idea=lambda a, b: False))
    assert relation.level == LEVEL_DISTINCT


def test_cross_run_distinct_counts_once():
    # Three runs of the same mechanism (identical structure): the earliest
    # created_at is kept, the rest are marked duplicates (FK rule 1).
    def item(sid, digest, created):
        return (sid, DedupKeys(structure=digest, graph=_graph(digest)),
                {"created_at": created})

    items = [
        item("run2:a1", "g-same", "2026-11-20T02:00:00+00:00"),
        item("run1:a1", "g-same", "2026-11-20T01:00:00+00:00"),  # earliest
        item("run3:a1", "g-same", "2026-11-20T03:00:00+00:00"),
        item("run1:a2", "g-other", "2026-11-20T01:30:00+00:00"),  # distinct
    ]
    duplicates = resolve_duplicates(items)
    assert duplicates == {"run2:a1": "run1:a1", "run3:a1": "run1:a1"}
    # The distinct-structure sample is never marked.
    assert "run1:a2" not in duplicates
