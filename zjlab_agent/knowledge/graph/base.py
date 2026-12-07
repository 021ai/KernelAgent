# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from zjlab_agent.knowledge.graph import knowledge_layout
from zjlab_agent.knowledge.graph.technique_reference import technique_texts


@dataclass(eq=False, repr=False)
class OptNode:
    """An identity-based node in the optimization knowledge graph."""

    level: int
    dsl: str
    opt_desc: str
    opt_parents: list[OptNode] = field(default_factory=list, init=False)
    opt_children: list[OptNode] = field(default_factory=list, init=False)

    def add_children(self, child_nodes: Iterable[OptNode]) -> None:
        """Append an ordered batch of child references."""
        _append_edge_batch(self.opt_children, child_nodes)

    def add_parents(self, parent_nodes: Iterable[OptNode]) -> None:
        """Append an ordered batch of parent references."""
        _append_edge_batch(self.opt_parents, parent_nodes)

    def __repr__(self) -> str:
        """String representation of the node for easy printing."""
        headline, _, remainder = self.opt_desc.partition("\n")
        if remainder or len(headline) > 120:
            headline = headline[:117] + "..."
        return f"OptNode at level {self.level}: ({headline})"


def _append_edge_batch(adjacency: list[OptNode], nodes: Iterable[OptNode]) -> None:
    """Materialize the iterable before mutating the adjacency list."""
    staged = tuple(nodes)
    adjacency.extend(staged)


def add_relation(parent: OptNode, children: Iterable[OptNode]) -> None:
    """Record the same edges in both directions, in input order."""
    edges = tuple(children)
    parent.add_children(edges)
    for child in edges:
        child.add_parents((parent,))


def walk_nodes(roots: Iterable[OptNode]) -> Iterator[OptNode]:
    """Visit each node once in breadth-first edge order."""
    queued: set[OptNode] = set()
    pending: deque[OptNode] = deque()
    for root in roots:
        if root not in queued:
            queued.add(root)
            pending.append(root)
    while pending:
        node = pending.popleft()
        yield node
        for child in node.opt_children:
            if child not in queued:
                queued.add(child)
                pending.append(child)


def _root() -> OptNode:
    return OptNode(level=0, dsl="text", opt_desc="root")


def _load_root(samples_dir: Path) -> OptNode:
    root = _root()
    bottlenecks = {
        name: OptNode(1, "text", text) for name, text in knowledge_layout.BOTTLENECKS.items()
    }
    techniques = {
        name: OptNode(2, "text", text) for name, text in technique_texts().items()
    }
    examples = {
        name: OptNode(3, "triton", (samples_dir / f"{name}.py").read_text())
        for name in knowledge_layout.SAMPLES
    }
    add_relation(root, bottlenecks.values())
    for parents, children, edges in (
        (bottlenecks, techniques, knowledge_layout.BOTTLENECK_EDGES),
        (techniques, examples, knowledge_layout.TECHNIQUE_EDGES),
    ):
        for parent, child_names in edges.items():
            add_relation(parents[parent], (children[name] for name in child_names))
    return root


def sample_directory() -> Path:
    """Locate the bundled Triton examples used by the optimization graph."""
    return Path(__file__).parent.parent / "triton_examples"


class OptHierarchy:
    def __init__(self, samples_dir: Path | None = None) -> None:
        self.root = _root() if samples_dir is None else _load_root(samples_dir)

    def get_root(self) -> OptNode:
        return self.__dict__["root"]

    def _set_root(self, node: OptNode) -> None:
        self.__dict__["root"] = node

    root = property(get_root, _set_root)

    def descendants(self) -> Iterator[OptNode]:
        """Walk the knowledge graph below its synthetic root in edge order."""
        return walk_nodes(self.get_root().opt_children)

    def hard_initialize(self, common_path: Path) -> None:
        """Replace the hierarchy after the complete graph has loaded."""
        self.root = _load_root(common_path)
