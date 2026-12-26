"""Weighted entity graph construction, deterministic label propagation, and summarization."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


class GraphRagError(ValueError):
    """Raised when graph triples or clustering parameters are invalid."""


@dataclass(frozen=True)
class Triple:
    """Directed weighted knowledge/code fact `(subject, relation, object)`."""

    subject: str
    relation: str
    object: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.subject.strip() or not self.relation.strip() or not self.object.strip():
            raise GraphRagError("Triple subject, relation, and object must be non-empty")
        if self.weight <= 0:
            raise GraphRagError("Triple weight must be positive")


@dataclass(frozen=True)
class EntityScore:
    """Degree and weighted centrality profile for an entity node."""

    entity: str
    degree: int
    weighted_degree: float
    normalized_centrality: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity": self.entity,
            "degree": self.degree,
            "weighted_degree": round(self.weighted_degree, 4),
            "normalized_centrality": round(self.normalized_centrality, 4),
        }


@dataclass(frozen=True)
class CommunitySummary:
    """Hierarchical summary for a detected graph community."""

    community_id: int
    entities: Tuple[str, ...]
    hub_entities: Tuple[EntityScore, ...]
    internal_triple_count: int
    bridge_triple_count: int
    salient_relations: Tuple[str, ...]
    summary_text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "community_id": self.community_id,
            "size": len(self.entities),
            "entities": list(self.entities),
            "hub_entities": [h.to_dict() for h in self.hub_entities],
            "internal_triple_count": self.internal_triple_count,
            "bridge_triple_count": self.bridge_triple_count,
            "salient_relations": list(self.salient_relations),
            "summary_text": self.summary_text,
        }


@dataclass(frozen=True)
class GraphSummaryReport:
    """Full GraphRAG community hierarchy and global digest."""

    node_count: int
    edge_count: int
    community_count: int
    iterations_run: int
    communities: Tuple[CommunitySummary, ...]
    global_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "community_count": self.community_count,
            "iterations_run": self.iterations_run,
            "global_summary": self.global_summary,
            "communities": [c.to_dict() for c in self.communities],
        }


def _coerce_triples(triples: Iterable[Any]) -> List[Triple]:
    items: List[Triple] = []
    for item in triples:
        if isinstance(item, Triple):
            items.append(item)
        elif isinstance(item, dict):
            items.append(
                Triple(
                    subject=str(item["subject"]),
                    relation=str(item["relation"]),
                    object=str(item["object"]),
                    weight=float(item.get("weight", 1.0)),
                )
            )
        elif isinstance(item, (tuple, list)) and len(item) in (3, 4):
            w = float(item[3]) if len(item) == 4 else 1.0
            items.append(Triple(subject=str(item[0]), relation=str(item[1]), object=str(item[2]), weight=w))
        else:
            raise GraphRagError(f"Unsupported triple representation: {item!r}")
    if not items:
        raise GraphRagError("At least one Triple is required to build a graph")
    return items


def _label_propagation(
    nodes: List[str],
    adj: Dict[str, Dict[str, float]],
    max_iterations: int,
) -> Tuple[Dict[str, str], int]:
    """Deterministic weighted label propagation with lexicographic tie-breaking."""
    labels: Dict[str, str] = {n: n for n in nodes}
    # Process higher-degree nodes first so hubs anchor communities cleanly
    ordered_nodes = sorted(nodes, key=lambda n: (-sum(adj[n].values()), n))

    iters = 0
    for it in range(1, max_iterations + 1):
        iters = it
        changed = False
        for node in ordered_nodes:
            neighbors = adj[node]
            if not neighbors:
                continue
            score_by_label: Dict[str, float] = defaultdict(float)
            for nb, w in neighbors.items():
                score_by_label[labels[nb]] += w
            # Choose label with highest neighbor weight; tie-break lexicographically
            best_label = min(
                score_by_label.keys(),
                key=lambda lbl: (-score_by_label[lbl], lbl),
            )
            if best_label != labels[node]:
                labels[node] = best_label
                changed = True
        if not changed:
            break
    return labels, iters


def summarize_graph(
    triples: Iterable[Any],
    max_iterations: int = 25,
    top_hubs: int = 3,
    top_relations: int = 5,
) -> GraphSummaryReport:
    """Cluster entities via LPA, rank degree centrality hubs, and synthesize summaries."""
    if max_iterations <= 0:
        raise GraphRagError("max_iterations must be positive")
    if top_hubs <= 0 or top_relations <= 0:
        raise GraphRagError("top_hubs and top_relations must be positive")

    triple_list = _coerce_triples(triples)
    adj: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    nodes_set: Set[str] = set()

    for t in triple_list:
        s = t.subject.strip()
        o = t.object.strip()
        nodes_set.add(s)
        nodes_set.add(o)
        if s != o:
            adj[s][o] += t.weight
            adj[o][s] += t.weight
        else:
            adj[s][o] += t.weight

    nodes = sorted(nodes_set)
    n_nodes = len(nodes)
    labels, iters = _label_propagation(nodes, adj, max_iterations=max_iterations)

    groups: Dict[str, List[str]] = defaultdict(list)
    for node in nodes:
        groups[labels[node]].append(node)

    # Sort communities by size descending, then name
    sorted_groups = sorted(groups.values(), key=lambda g: (-len(g), g[0]))

    node_to_cid: Dict[str, int] = {}
    for cid, members in enumerate(sorted_groups):
        for m in members:
            node_to_cid[m] = cid

    denom = max(1, n_nodes - 1)
    entity_scores: Dict[str, EntityScore] = {}
    for n in nodes:
        deg = len(adj[n])
        w_deg = sum(adj[n].values())
        entity_scores[n] = EntityScore(
            entity=n,
            degree=deg,
            weighted_degree=w_deg,
            normalized_centrality=deg / denom,
        )

    communities: List[CommunitySummary] = []
    for cid, members in enumerate(sorted_groups):
        member_set = set(members)
        ranked_members = sorted(
            members,
            key=lambda m: (-entity_scores[m].weighted_degree, -entity_scores[m].degree, m),
        )
        hubs = tuple(entity_scores[m] for m in ranked_members[:top_hubs])

        internal: List[Triple] = []
        bridges: List[Triple] = []
        for t in triple_list:
            s, o = t.subject.strip(), t.object.strip()
            if s in member_set and o in member_set:
                internal.append(t)
            elif s in member_set or o in member_set:
                bridges.append(t)

        salient_src = sorted(internal + bridges, key=lambda t: (-t.weight, t.subject, t.relation))
        seen_rel = set()
        salient_rels: List[str] = []
        for t in salient_src:
            rel_str = f"{t.subject.strip()} -[{t.relation.strip()}]-> {t.object.strip()}"
            if rel_str not in seen_rel:
                seen_rel.add(rel_str)
                salient_rels.append(rel_str)
            if len(salient_rels) >= top_relations:
                break

        hub_names = ", ".join(h.entity for h in hubs)
        rel_preview = "; ".join(salient_rels[:3]) if salient_rels else "no relations"
        summary_text = (
            f"Community {cid} ({len(members)} entities) anchored by [{hub_names}]: "
            f"{rel_preview}."
        )
        communities.append(
            CommunitySummary(
                community_id=cid,
                entities=tuple(ranked_members),
                hub_entities=hubs,
                internal_triple_count=len(internal),
                bridge_triple_count=len(bridges),
                salient_relations=tuple(salient_rels),
                summary_text=summary_text,
            )
        )

    top_global_hubs = sorted(entity_scores.values(), key=lambda e: (-e.weighted_degree, e.entity))[:3]
    global_summary = (
        f"Graph contains {n_nodes} entities across {len(communities)} communities; "
        f"top global hubs: {', '.join(h.entity for h in top_global_hubs)}."
    )
    return GraphSummaryReport(
        node_count=n_nodes,
        edge_count=len(triple_list),
        community_count=len(communities),
        iterations_run=iters,
        communities=tuple(communities),
        global_summary=global_summary,
    )
