"""Shared temporal-edge normalization, timestamp grouping, and sliding windows."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

#: Canonical in-memory representation of a timestamped edge.
Edge = Tuple[int, int, float]


def _edge_triple(edge: Any) -> Edge:
    """Coerce one edge of any supported representation into ``(u, v, t)``."""
    if isinstance(edge, dict):
        try:
            return int(edge["u"]), int(edge["v"]), edge["timestamp"]
        except KeyError as error:  # pragma: no cover - defensive
            raise ValueError(f"edge dict must contain 'u', 'v', 'timestamp': {edge!r}") from error
    if hasattr(edge, "u_id") and hasattr(edge, "v_id"):
        return int(edge.u_id), int(edge.v_id), edge.t
    if isinstance(edge, (tuple, list)) and len(edge) >= 3:
        return int(edge[0]), int(edge[1]), edge[2]
    raise TypeError(f"unsupported temporal edge representation: {edge!r}")


def normalize_edges(edges: Iterable[Any]) -> List[Edge]:
    """Return ``edges`` as a list of ``(u, v, t)`` triples."""
    return [_edge_triple(edge) for edge in edges]


def dedup_undirected(edges: Iterable[Any]) -> List[Edge]:
    """Drop the mirrored copy of an undirected interaction."""
    seen = set()
    filtered: List[Edge] = []
    for edge in normalize_edges(edges):
        u, v, t = edge
        reverse_key = (v, u, t)
        if reverse_key in seen:
            continue
        seen.add((u, v, t))
        filtered.append(edge)
    return filtered


def sort_edges(edges: Iterable[Any]) -> List[Edge]:
    """Return the edges sorted chronologically (ties broken by node ids)."""
    return sorted(normalize_edges(edges), key=lambda edge: (edge[2], edge[0], edge[1]))


def group_edges_by_time(edges: Iterable[Any]) -> Dict[float, List[Tuple[int, int]]]:
    """Group directed endpoint pairs by timestamp."""
    grouped: Dict[float, List[Tuple[int, int]]] = defaultdict(list)
    for u, v, t in normalize_edges(edges):
        grouped[t].append((u, v))
    return dict(sorted(grouped.items()))


def temporal_neighborhoods(
    edges: Iterable[Any],
    *,
    undirected: bool = True,
    dedup: bool = True,
) -> Dict[float, Dict[int, set]]:
    """Return ``{t: {v: N^(t)(v)}}`` with ``N^(t)(v)`` a set of neighbour ids."""
    prepared = dedup_undirected(edges) if dedup else normalize_edges(edges)
    neighborhoods: Dict[float, Dict[int, set]] = defaultdict(lambda: defaultdict(set))
    for u, v, t in prepared:
        neighborhoods[t][v].add(u)
        if undirected:
            neighborhoods[t][u].add(v)
    return {t: dict(per_node) for t, per_node in sorted(neighborhoods.items())}


def node_activity(edges: Iterable[Any], num_nodes: int, *, dedup: bool = True) -> List[int]:
    """Return the number of interactions involving each node."""
    prepared = dedup_undirected(edges) if dedup else normalize_edges(edges)
    counts = [0] * num_nodes
    for u, v, _ in prepared:
        if 0 <= u < num_nodes:
            counts[u] += 1
        if 0 <= v < num_nodes:
            counts[v] += 1
    return counts


def neighbor_activity(
    neighborhoods: Dict[float, Dict[int, set]],
    num_nodes: int,
) -> List[int]:
    """Return ``sum_t |N^(t)(v)|`` for every node.

    This is the multiplicity-weighted activity used by the temporal profile
    ``t(v)`` of the paper, so that its denominator matches the formula.
    """
    counts = [0] * num_nodes
    for per_node in neighborhoods.values():
        for node, neighbors in per_node.items():
            if 0 <= node < num_nodes:
                counts[node] += len(neighbors)
    return counts


def max_timestamp(edges: Iterable[Any]) -> float:
    """Return the largest timestamp, or ``0`` for an empty edge set."""
    triples = normalize_edges(edges)
    return max((t for _, _, t in triples), default=0)


def min_timestamp(edges: Iterable[Any]) -> float:
    """Return the smallest timestamp, or ``0`` for an empty edge set."""
    triples = normalize_edges(edges)
    return min((t for _, _, t in triples), default=0)


def sliding_windows(
    t_min: float,
    t_max: float,
    window: float,
    stride: float,
) -> List[Tuple[float, float]]:
    """Return the inclusive sliding windows ``[t_i, t_i + window]``."""
    if window <= 0:
        raise ValueError("window must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if t_max < t_min:
        return []
    windows: List[Tuple[float, float]] = []
    index = 0
    while True:
        start = t_min + index * stride
        if start > t_max:
            break
        windows.append((start, start + window))
        index += 1
    return windows


def time_bin(t: float, window_start: float, bin_size: float) -> int:
    """Return the discretised relative timestamp ``floor((t - t_i) / delta)``."""
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    return int(math.floor((t - window_start) / bin_size))


def default_window_parameters(t_max: float) -> Tuple[int, float, int]:
    """Return ``(window, stride, bin_size)`` as prescribed by the paper.

    ``dt = floor(sqrt(t_max))``, ``s = dt / 2`` and ``delta = floor(sqrt(dt))``.
    """
    window = int(math.floor(math.sqrt(max(t_max, 1.0))))
    window = max(window, 1)
    stride = window / 2.0
    bin_size = max(int(math.floor(math.sqrt(window))), 1)
    return window, stride, bin_size


def windows_from_edges(edges: Iterable[Any], window: float, stride: float) -> List[Tuple[float, float]]:
    """Convenience wrapper returning the windows spanning the observed range."""
    triples = normalize_edges(edges)
    if not triples:
        return []
    return sliding_windows(min(t for _, _, t in triples), max(t for _, _, t in triples), window, stride)


def infer_num_nodes(edges: Iterable[Any]) -> int:
    """Return ``max(endpoint) + 1`` for an edge collection (0 when empty)."""
    triples = normalize_edges(edges)
    if not triples:
        return 0
    return max(max(u, v) for u, v, _ in triples) + 1


def edges_to_dataframe_rows(edges: Iterable[Any]) -> List[Tuple[int, int, float]]:
    """Return edges as rows, useful when exporting a temporal graph."""
    return sort_edges(edges)


def chunked(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    """Yield consecutive chunks of ``items`` of at most ``size`` elements."""
    if size <= 0:
        raise ValueError("size must be positive")
    for start in range(0, len(items), size):
        yield items[start:start + size]
