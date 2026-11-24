"""Chronological label concatenation within each temporal window."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, List, Sequence, Tuple

import numpy as np

from common.temporal import infer_num_nodes, max_timestamp, min_timestamp, sliding_windows

from .config import InitialLabelSource, TWLConfig
from .windows import TWLWindowParameters, _prepare_edges, _window_neighborhoods, fit_window_parameters


@dataclass(frozen=True)
class GraphTemporalLabels:
    """Temporal WL labels of one graph.

    ``labels[i][h][v]`` is ``ell_v^(h,i)``: the label of node ``v`` in window
    ``i`` at refinement iteration ``h``, with ``h = 0`` the initial label.  The
    container is only a convenience for callers that want to inspect or cache
    the labels; the feature map itself is built from :meth:`iter_labels`.
    """

    windows: Tuple[Tuple[float, float], ...]
    labels: Tuple[Tuple[Tuple[str, ...], ...], ...]
    num_nodes: int

    @property
    def num_windows(self) -> int:
        """Return the number of active windows ``K``."""
        return len(self.windows)

    @property
    def iterations(self) -> int:
        """Return the number of refinement iterations ``H``."""
        return max((len(levels) for levels in self.labels), default=0) - 1

    def iter_labels(self, *, include_initial: bool = True) -> Iterator[str]:
        """Yield labels across windows, optionally excluding level h=0."""
        for levels in self.labels:
            for level in levels[0 if include_initial else 1:]:
                yield from level


def _num_nodes(graph: Any, edges: Sequence[Tuple[int, int, float]]) -> int:
    """Return the number of nodes, reconciling the declaration and the edges."""
    declared = 0
    getter = getattr(graph, "get_num_nodes", None)
    if callable(getter):
        declared = int(getter())
    return max(declared, infer_num_nodes(edges))


def _refine(previous_label: str, interactions: Iterable[Tuple[float, str, int]]) -> str:
    """Append each time bin and full neighbor label in (timestamp, label) order."""
    ordered = sorted(interactions, key=lambda interaction: (interaction[0], interaction[1]))
    return previous_label + "".join(f"{t_hat}{label}" for _, label, t_hat in ordered)


def _timed_records(graph: Any, num_nodes: int) -> List[List[Tuple[float, Any]]]:
    """Return the per-node ``[(timestamp, label)]`` records sorted by timestamp."""
    raw = getattr(graph, "timed_node_labels", None) or []
    records: List[List[Tuple[float, Any]]] = []
    for index in range(num_nodes):
        entries = raw[index] if index < len(raw) else ()
        records.append(sorted((float(t), label) for t, label in entries))
    return records


def _timed_label(records: Sequence[Tuple[float, Any]], window_start: float) -> str:
    """Return the discrete label of a node at the window start ``t_i``.
    """
    if not records:
        return "C0"
    position = bisect_right([t for t, _ in records], window_start) - 1
    if position < 0:
        position = 0
    return f"L{records[position][1]}"


def _feature_labels(features: Any, num_nodes: int, window_start: float) -> List[str]:
    """Read categorical node labels from an N-by-T time-indexed matrix.
    """
    matrix = np.asarray(features)
    if matrix.ndim != 2:
        raise ValueError("dynamic node labels must be an N-by-T array")
    if matrix.shape[0] < num_nodes:
        raise ValueError(
            f"node features cover {matrix.shape[0]} nodes but the graph has {num_nodes}"
        )
    timestamp = math.floor(window_start)
    if timestamp < 0 or timestamp >= matrix.shape[1]:
        raise ValueError(
            f"window start {window_start} needs label column {timestamp}, "
            f"but dynamic labels cover timestamps 0..{matrix.shape[1] - 1}"
        )
    labels = []
    for value in matrix[:num_nodes, timestamp]:
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(value):
                raise ValueError("dynamic node labels must be finite")
            if value.is_integer():
                value = int(value)
        labels.append(f"L{value}")
    return labels


def _initial_labels(
    records: Sequence[Sequence[Tuple[float, Any]]],
    features: Any,
    num_nodes: int,
    window_start: float,
    source: InitialLabelSource,
    feature_bins: int,
) -> List[str]:
    """Return ``ell_v^(0,i)`` for every node of one window."""
    if source == "features":
        if features is None:
            raise ValueError("initial_label_source='features' requires node_features")
        return _feature_labels(features, num_nodes, window_start)
    if source == "timed-labels":
        return [_timed_label(records[v], window_start) for v in range(num_nodes)]
    return ["C0"] * num_nodes


def _resolve_label_source(
    graphs: Sequence[Any],
    config: TWLConfig,
    node_features: Sequence[Any] | None,
) -> InitialLabelSource:
    """Resolve ``initial_label_source='auto'`` against the available data."""
    if config.initial_label_source != "auto":
        return config.initial_label_source
    if any(getattr(graph, "timed_node_labels", None) for graph in graphs):
        return "timed-labels"
    if node_features is not None:
        return "features"
    return "constant"


def _graph_labels(
    graph: Any,
    features: Any,
    config: TWLConfig,
    source: InitialLabelSource,
    window_parameters: TWLWindowParameters,
) -> GraphTemporalLabels:
    """Compute the temporal WL labels of a single graph."""
    edges = _prepare_edges(graph, config)
    num_nodes = _num_nodes(graph, edges)
    if source == "features" and features is not None:
        matrix = np.asarray(features)
        if matrix.ndim != 2:
            raise ValueError("dynamic node labels must be an N-by-T array")
        num_nodes = max(num_nodes, matrix.shape[0])
    first, last = float(min_timestamp(edges)), float(max_timestamp(edges))
    window, stride, _ = window_parameters.graph_window_parameters(last - first)
    if window_parameters.window is not None:
        windows = sliding_windows(first, last, window, stride)
    else:
        assert window_parameters.num_windows is not None
        windows = [
            (first + index * stride, first + index * stride + window)
            for index in range(window_parameters.num_windows)
        ]
        # Inclusive bounds must retain the final event despite floating error.
        windows[-1] = (windows[-1][0], last)
    times = [t for _, _, t in edges]
    records = _timed_records(graph, num_nodes)

    per_window: List[Tuple[Tuple[str, ...], ...]] = []
    for start, end in windows:
        lower, upper = start, end
        if window_parameters.bin_size is None:
            # Include endpoints one floating-point step away from the computed bounds.
            lower, upper = math.nextafter(start, -math.inf), math.nextafter(end, math.inf)
        left, right = bisect_left(times, lower), bisect_right(times, upper)
        neighborhoods = _window_neighborhoods(
            edges[left:right], start, window, num_nodes,
            num_bins=window_parameters.num_bins, bin_size=window_parameters.bin_size,
            undirected=config.undirected,
        )
        current = _initial_labels(
            records, features, num_nodes, start, source, config.feature_bins
        )
        levels: List[Tuple[str, ...]] = [tuple(current)]
        for _ in range(config.iterations):
            current = [
                _refine(current[v], ((t, current[u], t_hat) for u, t, t_hat in neighborhoods[v]))
                for v in range(num_nodes)
            ]
            levels.append(tuple(current))
        per_window.append(tuple(levels))
    return GraphTemporalLabels(
        windows=tuple(windows), labels=tuple(per_window), num_nodes=num_nodes
    )


def windowed_labels(
    graphs: Iterable[Any],
    config: TWLConfig | None = None,
    *,
    node_features: Sequence[Any] | None = None,
    window_parameters: TWLWindowParameters | None = None,
) -> List[GraphTemporalLabels]:
    """Return the temporal WL labels of every graph.

    Parameters
    ----------
    graphs:
        Temporal graphs exposing ``edges`` (dicts, ``TemporalEdge`` objects or
        ``(u, v, t)`` tuples) and either ``get_num_nodes()`` or
        ``timed_node_labels``.
    config:
        :class:`TWLConfig`; the paper defaults are used when omitted.
    node_features:
        Optional per-graph ``(num_nodes, num_timestamps)`` dynamic label matrices.
        Entry [u, t] is node u's categorical label at absolute timestamp t.
        Each window initializes from column floor(window_start).

    Fixed stage and bin settings apply to all graphs. When a target duration
    is configured, ``window_parameters`` can carry the count resolved on a
    separate training collection.
    """
    resolved = TWLConfig() if config is None else config
    graph_list = list(graphs)
    if node_features is not None and len(node_features) != len(graph_list):
        raise ValueError("node_features must provide one feature matrix per graph")
    parameters = fit_window_parameters(graph_list, resolved) if window_parameters is None else window_parameters
    source = _resolve_label_source(graph_list, resolved, node_features)
    return [
        _graph_labels(
            graph,
            None if node_features is None else node_features[index],
            resolved,
            source,
            parameters,
        )
        for index, graph in enumerate(graph_list)
    ]
