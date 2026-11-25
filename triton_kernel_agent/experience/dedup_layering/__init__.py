"""L3 dedup & layering (M2.3): shared dedup keys, self-reuse guard, birth cells.

This package is the single implementation of the three-level dedup keys and
relation classification consumed by both the M2.2 export gate and the M2.3
transfer-metric calculators.  It composes existing primitives
(``graph_identity.same_graph`` / ``subgraph.contained_region`` /
``quality.same_idea`` / hw_kb ``mechanism_dedup_key``) without re-implementing
them, and never mutates ledger state.
"""
from __future__ import annotations

from .keys import (
    DedupKeys,
    DupRelation,
    DedupRepo,
    compute_dedup_keys,
    classify_dup_relation,
    resolve_duplicates,
    LEVEL_EXACT,
    LEVEL_SUBSTRUCTURE,
    LEVEL_NEAR_TEXT,
    LEVEL_DISTINCT,
)
from .self_reuse import SelfReuseVerdict, is_self_reuse
from .birth_cell import (
    birth_cell_for_attempt,
    attach_birth_cell,
    birth_cells_for_bundle,
)
from .transfer_metrics import (
    CohortSpec,
    TransferMetrics,
    compute_transfer_metrics,
    COHORT_DISCLAIMER,
)
from .layers import (
    LayerRef,
    assign_tier,
    TIER_RAW,
    TIER_CERTIFIED,
    TIER_EXPORTED,
    TIER_ARCHIVE,
)

__all__ = [
    "DedupKeys",
    "DupRelation",
    "DedupRepo",
    "compute_dedup_keys",
    "classify_dup_relation",
    "resolve_duplicates",
    "LEVEL_EXACT",
    "LEVEL_SUBSTRUCTURE",
    "LEVEL_NEAR_TEXT",
    "LEVEL_DISTINCT",
    "SelfReuseVerdict",
    "is_self_reuse",
    "birth_cell_for_attempt",
    "attach_birth_cell",
    "birth_cells_for_bundle",
    "CohortSpec",
    "TransferMetrics",
    "compute_transfer_metrics",
    "COHORT_DISCLAIMER",
    "LayerRef",
    "assign_tier",
    "TIER_RAW",
    "TIER_CERTIFIED",
    "TIER_EXPORTED",
    "TIER_ARCHIVE",
]
