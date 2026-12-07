"""Three-level dedup keys + relation classification (M2.3 functions 1 & 2).

Levels (single source of semantics, shared by the M2.2 export gate and the
M2.3 transfer metrics):

- ``mechanism``: L1 mechanism-level key, reusing the hw_kb entry's
  ``mechanism_dedup_key`` when the sample carries an entry; empty otherwise.
- ``structure``: L2 structure-level key under ``same_graph`` semantics — the
  canonicalized graph digest; empty (and flagged) when no graph is recorded.
- ``text``: L3 text-level key under ``quality.scope_key`` semantics — a digest
  of the normalized text; empty (and flagged) when no text is present.

Missing keys are never silent empty strings: ``DedupKeys.flags`` records
``no_mechanism`` / ``no_graph`` / ``no_text`` explicitly.

``classify_dup_relation`` mechanizes FK appendix-E rule 1 ("cross-run reuse
counts once"): exact (same_graph) > substructure (contained_region, either
direction) > near_text (jaccard) > distinct.  ``resolve_duplicates`` keeps the
earliest ``birth_cell.created_at`` inside a relation group and marks the rest
``dedup_duplicate_of``.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

SCHEMA_VERSION = "dedup_layering_v1"

# Relation levels.
LEVEL_EXACT = "exact"
LEVEL_SUBSTRUCTURE = "substructure"
LEVEL_NEAR_TEXT = "near_text"
LEVEL_DISTINCT = "distinct"

# Missing-key flags (never a silent empty string).
FLAG_NO_MECHANISM = "no_mechanism"
FLAG_NO_GRAPH = "no_graph"
FLAG_NO_TEXT = "no_text"

# Duplicate marker written by ``resolve_duplicates`` (FK rule 1).
DEDUP_DUPLICATE_OF = "dedup_duplicate_of"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _text_fingerprint(text: str) -> str:
    """quality.scope_key-semantics text fingerprint: normalized-text digest."""
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class DedupRepo:
    """Injected primitives so keys.py stays decoupled from concrete modules.

    ``same_graph(left, right) -> bool`` and
    ``contained_region(source, target) -> dict`` default to the experience
    primitives; tests may inject fakes.  ``same_idea`` defaults to the
    quality-gate Jaccard predicate.
    """

    same_graph: Callable[[dict, dict], bool] | None = None
    contained_region: Callable[[Any, Any], dict] | None = None
    same_idea: Callable[[str, str], bool] | None = None

    def graph_equal(self, left: dict, right: dict) -> bool:
        fn = self.same_graph
        if fn is None:
            from ..graph_identity import same_graph as fn  # lazy, CPU-safe
        return bool(fn(left, right))

    def region_contained(self, source: Any, target: Any) -> dict:
        fn = self.contained_region
        if fn is None:
            from ..subgraph import contained_region as fn  # lazy, CPU-safe
        return fn(source, target) or {}

    def idea_equal(self, left: str, right: str) -> bool:
        fn = self.same_idea
        if fn is None:
            from ..quality import same_idea as fn  # lazy, CPU-safe
        return bool(fn(left, right))


@dataclass(frozen=True)
class DedupKeys:
    """Three-level dedup keys for one sample/entry."""

    mechanism: str = ""
    structure: str = ""
    text: str = ""
    flags: frozenset[str] = frozenset()
    # Raw payloads retained for relation classification (never serialized into
    # the key itself): graph dicts for same_graph/contained_region, raw text
    # for same_idea.
    graph: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    signature: Any = None  # OperatorSignature when available (subgraph input)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "mechanism": self.mechanism,
            "structure": self.structure,
            "text": self.text,
            "flags": sorted(self.flags),
        }


def _mechanism_key(sample: Any) -> str:
    """Reuse the M2.1 hw_kb mechanism_dedup_key when an entry is present."""
    entry = getattr(sample, "entry", None) or (
        sample.get("entry") if isinstance(sample, dict) else None
    )
    if entry is None:
        return ""
    key_fn = getattr(entry, "mechanism_dedup_key", None)
    if callable(key_fn):
        return str(key_fn())
    if isinstance(entry, dict):
        blob = json.dumps(
            {"mechanism": _normalize_text(str(entry.get("mechanism") or "")),
             "applicability": entry.get("applicability") or {}},
            sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]
    return ""


def _graph_payload(sample: Any) -> dict[str, Any]:
    """Extract the graph dict used by same_graph semantics."""
    graph = getattr(sample, "graph", None)
    if graph is None and isinstance(sample, dict):
        graph = sample.get("graph")
    if graph is None:
        sig = getattr(sample, "signature", None)
        if sig is None and isinstance(sample, dict):
            sig = sample.get("signature")
        if sig is not None and getattr(sig, "graph_digest", ""):
            graph = {
                "graph_digest": sig.graph_digest,
                "graph_nodes": [dict(n) for n in getattr(sig, "graph_nodes", ())],
                "graph_tensor_specs": dict(getattr(sig, "graph_tensor_specs", {}) or {}),
            }
    return dict(graph) if isinstance(graph, dict) else {}


def _raw_text(sample: Any) -> str:
    for name in ("text", "lesson", "kernel_code"):
        value = getattr(sample, name, None)
        if value is None and isinstance(sample, dict):
            value = sample.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def compute_dedup_keys(sample: Any, *, repo: DedupRepo | None = None) -> DedupKeys:
    """Function 1: three-level dedup keys with explicit missing-key flags."""
    mechanism = _mechanism_key(sample)
    graph = _graph_payload(sample)
    structure = str(graph.get("graph_digest") or "")
    raw_text = _raw_text(sample)
    text = _text_fingerprint(raw_text) if raw_text else ""
    flags: set[str] = set()
    if not mechanism:
        flags.add(FLAG_NO_MECHANISM)
    if not structure:
        flags.add(FLAG_NO_GRAPH)
    if not text:
        flags.add(FLAG_NO_TEXT)
    signature = getattr(sample, "signature", None)
    if signature is None and isinstance(sample, dict):
        signature = sample.get("signature")
    return DedupKeys(
        mechanism=mechanism,
        structure=structure,
        text=text,
        flags=frozenset(flags),
        graph=graph,
        raw_text=raw_text,
        signature=signature,
    )


@dataclass(frozen=True)
class DupRelation:
    """Function 2 result: pairwise dedup relation."""

    level: str  # LEVEL_EXACT | LEVEL_SUBSTRUCTURE | LEVEL_NEAR_TEXT | LEVEL_DISTINCT
    method: str = ""  # same_graph | contained_region | jaccard | ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "method": self.method, "evidence": self.evidence}


def classify_dup_relation(
    a: DedupKeys, b: DedupKeys, *, repo: DedupRepo | None = None
) -> DupRelation:
    """Function 2: exact > substructure > near_text > distinct."""
    repo = repo or DedupRepo()
    if a.structure and b.structure:
        if a.structure == b.structure or repo.graph_equal(a.graph, b.graph):
            return DupRelation(LEVEL_EXACT, "same_graph",
                               {"structure": a.structure})
        # Substructure: a whole recorded region of one side embeds in the other
        # (either direction).  Never attribute a whole-task lesson to a shared
        # fragment — the evidence records the direction explicitly.
        if a.signature is not None and b.signature is not None:
            forward = repo.region_contained(a.signature, b.signature)
            if forward:
                return DupRelation(LEVEL_SUBSTRUCTURE, "contained_region",
                                   {"direction": "a_in_b",
                                    "match": dict(forward)})
            backward = repo.region_contained(b.signature, a.signature)
            if backward:
                return DupRelation(LEVEL_SUBSTRUCTURE, "contained_region",
                                   {"direction": "b_in_a",
                                    "match": dict(backward)})
        return DupRelation(LEVEL_DISTINCT)
    # No structure on at least one side: text-level fallback, conservative.
    if a.text and b.text and repo.idea_equal(a.raw_text, b.raw_text):
        return DupRelation(LEVEL_NEAR_TEXT, "jaccard", {"text": a.text})
    return DupRelation(LEVEL_DISTINCT)


def resolve_duplicates(
    items: Iterable[tuple[str, DedupKeys, Any]],
    *,
    repo: DedupRepo | None = None,
    levels: frozenset[str] = frozenset({LEVEL_EXACT, LEVEL_SUBSTRUCTURE}),
) -> dict[str, str]:
    """FK rule 1 mechanized: within a duplicate group keep the earliest
    ``birth_cell.created_at`` and mark the rest ``dedup_duplicate_of``.

    ``items`` yields ``(sample_id, keys, birth_cell)`` triples; the birth cell
    may be any object with ``created_at`` (or a dict carrying that key).
    Returns ``{sample_id: kept_sample_id}`` for the duplicates only.
    """
    repo = repo or DedupRepo()
    rows = list(items)

    def created_at(cell: Any) -> str:
        if cell is None:
            return ""
        value = getattr(cell, "created_at", None)
        if value is None and isinstance(cell, dict):
            value = cell.get("created_at")
        return str(value or "")

    parent: dict[str, str] = {sid: sid for sid, _, _ in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        parent[find(x)] = find(y)

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            sid_a, keys_a, _ = rows[i]
            sid_b, keys_b, _ = rows[j]
            relation = classify_dup_relation(keys_a, keys_b, repo=repo)
            if relation.level in levels:
                union(sid_a, sid_b)

    groups: dict[str, list[tuple[str, Any]]] = {}
    for sid, _, cell in rows:
        groups.setdefault(find(sid), []).append((sid, cell))

    duplicates: dict[str, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda item: (created_at(item[1]), item[0]))
        keeper = ordered[0][0]
        for sid, _ in ordered[1:]:
            duplicates[sid] = keeper
    return duplicates
