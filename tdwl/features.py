"""Node attributes for the initial TDWL state ``q_v^(0) = x_v || 0``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from common.temporal import normalize_edges
from tdwl.config import TDWLConfig


def _num_nodes(graph: Any) -> int:
    """Return the number of nodes of a temporal graph object."""
    if hasattr(graph, "get_num_nodes"):
        return int(graph.get_num_nodes())
    if hasattr(graph, "num_nodes"):
        return int(graph.num_nodes)
    if isinstance(graph, Mapping) and "num_nodes" in graph:
        return int(graph["num_nodes"])
    raise TypeError("graph must expose get_num_nodes() or num_nodes")


def _edges(graph: Any) -> list:
    """Return the edge collection of a temporal graph object."""
    if isinstance(graph, Mapping):
        return list(graph["edges"])
    return list(graph.edges)


def _timed_labels(graph: Any) -> Sequence | None:
    """Return the ``(timestamp, label)`` records of a graph, when available."""
    labels = getattr(graph, "timed_node_labels", None)
    if labels is None and isinstance(graph, Mapping):
        labels = graph.get("timed_node_labels")
    if labels is None:
        return None
    return labels


def time_indicator_features(
    timed_node_labels: Sequence[Sequence[Sequence[float]]],
    num_nodes: int,
    feature_dim: int,
) -> torch.Tensor:
    """Encode the label-change timestamp of every node as a step indicator."""
    features = torch.zeros((num_nodes, feature_dim), dtype=torch.float32)
    for node in range(min(num_nodes, len(timed_node_labels))):
        records = timed_node_labels[node]
        if len(records) == 2:
            change_time = int(records[1][0])
            if 0 <= change_time < feature_dim:
                features[node, change_time:] = 1.0
    return features


def degree_features(edges: Sequence, num_nodes: int) -> torch.Tensor:
    """Return the temporal degree of every node as a one-dimensional feature."""
    features = torch.zeros((num_nodes, 1), dtype=torch.float32)
    for u, v, _ in normalize_edges(edges):
        if 0 <= u < num_nodes:
            features[u, 0] += 1.0
        if 0 <= v < num_nodes:
            features[v, 0] += 1.0
    return features


def constant_features(num_nodes: int, feature_dim: int, value: float = 1.0) -> torch.Tensor:
    """Return a shared constant initialisation."""
    return torch.full((num_nodes, feature_dim), float(value), dtype=torch.float32)


def matrix_features(feature_matrix: np.ndarray | torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Validate and return a dense node-feature matrix."""
    tensor = torch.as_tensor(feature_matrix, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.reshape(-1, 1)
    if tensor.ndim != 2:
        raise ValueError("node feature matrix must be two-dimensional")
    if tensor.shape[0] != num_nodes:
        raise ValueError(
            f"node feature matrix has {tensor.shape[0]} rows but the graph has {num_nodes} nodes"
        )
    return tensor.clone()


def resolve_initial_features(
    graph: Any,
    config: TDWLConfig,
    feature_matrix: np.ndarray | torch.Tensor | None = None,
    *,
    degrees: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the attribute block of the initial state for one graph.

    ``config.feature_source`` selects the encoding.  ``"auto"`` prefers an
    explicitly supplied feature matrix, then the TU time-indicator encoding, and
    falls back to temporal degrees when neither is available. Precomputed
    ``degrees`` use the same interactions as the propagation index.
    """
    node_count = _num_nodes(graph) if degrees is None else len(degrees)
    source = config.feature_source

    if source == "constant":
        return constant_features(node_count, config.feature_dim)
    if feature_matrix is not None:
        return matrix_features(feature_matrix, node_count)
    if source == "matrix":
        raise ValueError("feature_source='matrix' requires a feature matrix")
    if source != "degree":
        labels = _timed_labels(graph)
        if labels:
            return time_indicator_features(labels, node_count, config.feature_dim)
    if degrees is not None:
        return degrees.to(torch.float32).reshape(-1, 1)
    return degree_features(_edges(graph), node_count)
