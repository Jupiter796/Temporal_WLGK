"""Stage boundaries and static snapshots with categorical node labels."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from common.temporal import dedup_undirected, normalize_edges, sliding_windows

from .config import DEFAULT_STAGE_COUNT, InitialLabelSource, SWLConfig


@dataclass(frozen=True)
class Snapshot:
    """The static graph induced by the edges in one stage.

    The adjacency and initial labels use compact indices in order of the
    original node IDs.
    """

    start: float
    end: float
    node_labels: Tuple[str, ...]
    adjacency: Tuple[Tuple[int, ...], ...]
    undirected: bool = True

    @property
    def num_nodes(self) -> int:
        """Return ``|V|``."""
        return len(self.node_labels)

    @property
    def num_edges(self) -> int:
        """Return the number of distinct static edges."""
        entries = sum(len(neighbors) for neighbors in self.adjacency)
        if not self.undirected:
            return entries
        loops = sum(node in neighbors for node, neighbors in enumerate(self.adjacency))
        return (entries + loops) // 2


@dataclass(frozen=True)
class SWLWindowParameters:
    """A shared stage grid specification, with optional legacy window settings."""

    max_lifespan: float | None
    target_window: float | None
    num_windows: int | None
    overlap: float
    window: float | None = None
    stride: float | None = None

    def graph_window_parameters(self, lifespan: float) -> Tuple[float, float]:
        if self.window is not None:
            return self.window, float(self.stride)
        assert self.num_windows is not None
        duration = lifespan / (self.num_windows - (self.num_windows - 1) * self.overlap)
        return duration, (1 - self.overlap) * duration


def fit_window_parameters(
    reference_graphs: Iterable[Any], config: SWLConfig | None = None,
) -> SWLWindowParameters:
    """Resolve the shared stage parameters, fitting only for a target duration."""
    resolved = SWLConfig() if config is None else config
    if resolved.window is not None:
        stride = resolved.stride or (1 - resolved.overlap) * resolved.window
        return SWLWindowParameters(None, None, None, resolved.overlap, resolved.window, stride)

    maximum = None
    target = resolved.target_window
    count = resolved.num_windows or DEFAULT_STAGE_COUNT
    if target is not None and resolved.num_windows is None:
        maximum = 0.0
        for graph in reference_graphs:
            times = [t for _, _, t in _graph_edges(graph)]
            if times:
                maximum = max(maximum, float(max(times) - min(times)))
        count = 1 + math.ceil(max(0.0, maximum - target) / ((1 - resolved.overlap) * target))
    return SWLWindowParameters(maximum, target, count, resolved.overlap)


def resolve_window_parameters(
    t_max: float,
    config: SWLConfig | None = None,
) -> Tuple[float, float]:
    """Return the stage duration and stride for a graph of lifespan t_max."""
    from types import SimpleNamespace

    if not math.isfinite(t_max) or t_max < 0:
        raise ValueError("reference lifespan must be finite and non-negative")
    reference = SimpleNamespace(edges=[(0, 0, 0), (0, 0, t_max)])
    return fit_window_parameters([reference], config).graph_window_parameters(t_max)


def _graph_edges(graph: Any) -> List[Tuple[int, int, float]]:
    edges = normalize_edges(getattr(graph, "edges", ()))
    if any(not math.isfinite(t) for _, _, t in edges):
        raise ValueError("timestamps must be finite")
    return edges


def _timed_records(
    graph: Any, edges: Sequence[Tuple[int, int, float]],
) -> Dict[int, List[Tuple[float, Any]]]:
    """Return the per-node ``[(timestamp, label)]`` records sorted by timestamp."""
    raw = getattr(graph, "timed_node_labels", None) or []
    nodes = {node for u, v, _ in edges for node in (u, v)}
    return {
        node: sorted((float(t), label) for t, label in raw[node])
        for node in nodes if 0 <= node < len(raw)
    }


def _timed_label(records: Sequence[Tuple[float, Any]], window_start: float) -> str:
    """Return the discrete label carried by a node at the window start ``t_i``."""
    if not records:
        return "C0"
    position = bisect_right([t for t, _ in records], window_start) - 1
    if position < 0:
        position = 0
    return f"L{records[position][1]}"


def _feature_labels(matrix: np.ndarray, nodes: Sequence[int], window_start: float) -> List[str]:
    """Read dynamic categorical labels for active nodes at floor(window_start)."""
    if not nodes:
        return []
    if nodes[0] < 0 or nodes[-1] >= matrix.shape[0]:
        raise ValueError(
            f"node features cover IDs 0..{matrix.shape[0] - 1}, "
            f"but the snapshot uses IDs {nodes[0]}..{nodes[-1]}"
        )
    timestamp = math.floor(window_start)
    if timestamp < 0 or timestamp >= matrix.shape[1]:
        raise ValueError(
            f"window start {window_start} needs label column {timestamp}, "
            f"but dynamic labels cover timestamps 0..{matrix.shape[1] - 1}"
        )
    labels = []
    for value in matrix[list(nodes), timestamp]:
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(value):
                raise ValueError("dynamic node labels must be finite")
            if value.is_integer():
                value = int(value)
        labels.append(f"L{value}")
    return labels


def _resolve_label_source(
    graph: Any,
    config: SWLConfig,
    features: Any,
) -> InitialLabelSource:
    """Resolve ``initial_label_source='auto'`` against the available data."""
    if config.initial_label_source != "auto":
        return config.initial_label_source
    if getattr(graph, "timed_node_labels", None):
        return "timed-labels"
    if features is not None:
        return "features"
    return "constant"


def build_snapshots(
    graph: Any,
    config: SWLConfig | None = None,
    *,
    node_features: Any = None,
    window_parameters: SWLWindowParameters | None = None,
) -> List[Snapshot]:
    """Build the edge-induced snapshots on this graph's observed lifespan.

    Bounds are inclusive. Repeated interactions between the same endpoints
    contribute one static edge. If supplied, the N-by-T dynamic label matrix
    is read at floor(stage_start) for each active node.
    """
    resolved = SWLConfig() if config is None else config
    edges = _graph_edges(graph)
    if resolved.undirected and resolved.dedup_edges:
        edges = dedup_undirected(edges)
    edges.sort(key=lambda edge: (edge[2], edge[0], edge[1]))

    source = _resolve_label_source(graph, resolved, node_features)
    matrix = None
    if source == "features":
        if node_features is None:
            raise ValueError("initial_label_source='features' requires node features")
        matrix = np.asarray(node_features)
        if matrix.ndim != 2:
            raise ValueError("dynamic node labels must be an N-by-T array")

    parameters = window_parameters or fit_window_parameters([graph], resolved)
    first, last = (edges[0][2], edges[-1][2]) if edges else (0.0, 0.0)
    window, stride = parameters.graph_window_parameters(last - first)
    if parameters.window is not None:
        windows = sliding_windows(first, last, window, stride)
    else:
        assert parameters.num_windows is not None
        starts = [first + i * stride for i in range(parameters.num_windows)]
        windows = [(start, start + window) for start in starts]
        windows[-1] = (windows[-1][0], last)
    times = [t for _, _, t in edges]
    records = _timed_records(graph, edges) if source == "timed-labels" else {}

    snapshots: List[Snapshot] = []
    for start, end in windows:
        window_edges = edges[bisect_left(times, start) : bisect_right(times, end)]
        neighbors: Dict[int, set[int]] = {}
        for u, v, _t in window_edges:
            neighbors.setdefault(v, set()).add(u)
            source_neighbors = neighbors.setdefault(u, set())
            if resolved.undirected:
                source_neighbors.add(v)
        nodes = sorted(neighbors)
        local_index = {node: i for i, node in enumerate(nodes)}
        if matrix is not None:
            labels = _feature_labels(matrix, nodes, start)
        else:
            labels = [_timed_label(records.get(node, ()), start) for node in nodes]
        snapshots.append(
            Snapshot(
                start=float(start),
                end=float(end),
                node_labels=tuple(labels),
                adjacency=tuple(
                    tuple(local_index[neighbor] for neighbor in sorted(neighbors[node]))
                    for node in nodes
                ),
                undirected=resolved.undirected,
            )
        )
    return snapshots
