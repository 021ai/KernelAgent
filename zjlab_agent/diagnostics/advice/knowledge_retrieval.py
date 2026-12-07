# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RAG-based prescriber for retrieving optimization patterns from the database.

This module provides embedding-based retrieval of optimization patterns from
a hierarchical knowledge base. The database is organized in 3 levels:
- L1: Bottleneck types (Compute, Memory, Under-utilization)
- L2: Optimization techniques (TMA, PID swizzling, Persistence)
- L3: Code examples (matmul.py, matmul_sw.py, etc.)

Usage:
    prescriber = RAGPrescriber(database_path=Path("..."))

    # Retrieve best matching pattern for an optimization hint
    opt_node, similarity_scores = prescriber.retrieve("use TMA for memory optimization")

    # Build context from the retrieved node (traverses to leaf code examples)
    context = prescriber.build_context(opt_node)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from math import isnan
from pathlib import Path

import numpy as np

from zjlab_agent.knowledge.graph import base as knowledge_database
from zjlab_agent.knowledge.graph.base import OptHierarchy, OptNode, walk_nodes
from zjlab_agent.platform.interfaces import KnowledgeResult, empty_knowledge_result


_EMBEDDING_MODEL = "text-embedding-3-large"


@dataclass(frozen=True)
class KnowledgeIndex:
    hierarchy: OptHierarchy
    embeddings: dict[OptNode, tuple[np.ndarray, float]]


class RAGPrescriber:
    """
    Embedding-based retriever for optimization patterns.

    Uses OpenAI embeddings to find the most similar optimization node
    based on the optimization prompt, then traverses to leaf nodes
    to collect code examples.
    """

    def __init__(
        self,
        database_path: Path | None = None,
        logger: logging.Logger | None = None,
    ):
        """
        Initialize the RAG prescriber.

        Args:
            database_path: Path to code_samples directory. Defaults to
                           zjlab_agent/knowledge/triton_examples
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self._index: KnowledgeIndex | None = None
        samples = database_path if database_path is not None else knowledge_database.sample_directory()
        self._initialize_database(samples)

    @property
    def opt_hierarchy(self) -> OptHierarchy | None:
        index = self._index
        return index.hierarchy if index is not None else None

    def _initialize_database(self, db_path: Path) -> None:
        """Publish a complete knowledge graph and its search embeddings."""
        if not db_path.exists():
            self.logger.warning(f"RAG database path not found: {db_path}")
            return

        hierarchy = OptHierarchy(db_path)
        embeddings = {}
        for node in hierarchy.descendants():
            if node.opt_children:
                vector = np.array(self._embed_query(node.opt_desc))
                embeddings[node] = (vector, np.linalg.norm(vector))
        self._index = KnowledgeIndex(hierarchy, embeddings)
        self.logger.info(f"Precomputed embeddings for {len(embeddings)} L1/L2 nodes")
        self.logger.info(f"Initialized RAG database from {db_path}")

    @cached_property
    def _embedding_client(self):
        from openai import OpenAI

        return OpenAI()

    def _embed_query(self, text: str) -> list[float]:
        reply = self._embedding_client.embeddings.create(model=_EMBEDDING_MODEL, input=text)
        return reply.data[0].embedding

    def retrieve(self, opt_prompt: str) -> KnowledgeResult[dict[OptNode, float]]:
        """
        Retrieve the most relevant optimization node using embedding similarity.

        Computes similarity against precomputed L1/L2 node embeddings and returns
        the node with highest similarity. Use build_context() to traverse down
        to L3 code examples.

        Args:
            opt_prompt: Description of the desired optimization
                        (e.g., "use TMA for memory optimization")

        Returns:
            Tuple of (best_matching_node, similarity_scores_dict)
        """
        index = self._index
        if index is None:
            self.logger.warning("Database not initialized")
            return empty_knowledge_result({})

        query = np.asarray(self._embed_query(opt_prompt))
        query_norm = np.linalg.norm(query)
        opt_similarity = {}
        for node, (vector, norm) in index.embeddings.items():
            product = np.dot(query, vector)
            opt_similarity[node] = product / (query_norm * norm) if query_norm and norm else 0.0
        if not opt_similarity:
            return empty_knowledge_result({})

        score_for = opt_similarity.__getitem__
        if any(isnan(score) for score in opt_similarity.values()):
            # NaNs are unordered. Keep the historical stable sort in this case.
            best_node = sorted(opt_similarity, key=score_for, reverse=True)[0]
        else:
            best_node = max(opt_similarity, key=score_for)
        score = score_for(best_node)
        self.logger.info(
            f"Retrieved optimization pattern (similarity={score:.3f}): "
            f"{best_node.opt_desc[:80]}..."
        )

        return best_node, opt_similarity

    def build_context(
        self,
        opt_node: OptNode,
        max_chars: int = 8192,
        max_code_examples: int = 2,
    ) -> str:
        return render_knowledge_context(
            opt_node, max_chars=max_chars, max_code_examples=max_code_examples, logger=self.logger,
        )


def render_knowledge_context(
    opt_node: OptNode,
    *,
    max_chars: int = 8192,
    max_code_examples: int = 2,
    logger: logging.Logger | None = None,
) -> str:
    """Build prompt context from a retrieved node and its descendants."""
    techniques, examples = [], []
    for node in walk_nodes((opt_node,)):
        destination = techniques if node.opt_children else examples
        destination.append(node.opt_desc.strip())

    separator = "\n\n---\n\n"
    sections = []
    if techniques:
        sections.append("## Optimization Technique\n\n" + separator.join(techniques))
    if examples:
        code = separator.join(examples[:max_code_examples])
        if len(examples) > max_code_examples:
            code += f"\n\n(Showing {max_code_examples} of {len(examples)} examples)"
        sections.append("## Code Examples\n\n" + code)
    context = separator.join(sections)

    # Truncate if over budget
    if len(context) > max_chars:
        context = context[:max_chars] + "\n\n... (truncated)"
        (logger or logging.getLogger(__name__)).warning(
            f"Context truncated from {len(context)} to {max_chars} chars"
        )

    return context
