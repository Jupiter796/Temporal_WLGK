"""Graph distances and Gram matrix construction for Stage-wise WL."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence, Tuple

import numpy as np

from .alignment import DUMMY_DISTANCE, _aligned_distance, align_snapshots, matching_cost
from .config import DEFAULT_SIGMA, DEFAULT_STAGE_COUNT, GAP_WEIGHT, InitialLabelSource, SWLConfig
from .features import (
    CODE_WIDTH,
    FeatureMap,
    _snapshot_features,
    snapshot_cost_matrix,
    snapshot_wl_features,
    wl_kernel,
)
from .snapshots import (
    Snapshot,
    SWLWindowParameters,
    build_snapshots,
    fit_window_parameters,
    resolve_window_parameters,
)

__all__ = [
    "CODE_WIDTH",
    "DEFAULT_SIGMA",
    "DEFAULT_STAGE_COUNT",
    "DUMMY_DISTANCE",
    "GAP_WEIGHT",
    "FeatureMap",
    "InitialLabelSource",
    "SWLConfig",
    "SWLWindowParameters",
    "Snapshot",
    "align_snapshots",
    "build_snapshots",
    "fit_window_parameters",
    "kernel_from_distances",
    "matching_cost",
    "resolve_sigma",
    "resolve_window_parameters",
    "snapshot_cost_matrix",
    "snapshot_wl_features",
    "ta_swl_alignment",
    "ta_swl_distance",
    "ta_swl_distance_matrix",
    "ta_swl_kernel_matrix",
    "wl_kernel",
]


def ta_swl_alignment(
    graph_a: Any,
    graph_b: Any,
    config: SWLConfig | None = None,
    *,
    node_features_a: Any = None,
    node_features_b: Any = None,
    window_parameters: SWLWindowParameters | None = None,
) -> Tuple[float, Tuple[Tuple[int, int], ...]]:
    """Return ``(F(k, k) / k, matching)`` for two graphs on the shared stage grid."""
    resolved = SWLConfig() if config is None else config
    parameters = window_parameters or fit_window_parameters([graph_a, graph_b], resolved)
    features_a = _snapshot_features(graph_a, resolved, node_features_a, parameters)
    features_b = _snapshot_features(graph_b, resolved, node_features_b, parameters)
    return _aligned_distance(features_a, features_b, resolved)


def ta_swl_distance(
    graph_a: Any,
    graph_b: Any,
    config: SWLConfig | None = None,
    *,
    node_features_a: Any = None,
    node_features_b: Any = None,
    window_parameters: SWLWindowParameters | None = None,
) -> float:
    """Return the minimum SWL alignment cost per stage."""
    return ta_swl_alignment(
        graph_a,
        graph_b,
        config,
        node_features_a=node_features_a,
        node_features_b=node_features_b,
        window_parameters=window_parameters,
    )[0]


def ta_swl_distance_matrix(
    graphs: Iterable[Any],
    config: SWLConfig | None = None,
    progress: bool = False,
    *,
    node_features: Sequence[Any] | None = None,
    window_parameters: SWLWindowParameters | None = None,
) -> np.ndarray:
    """Return pairwise SWL alignment costs per stage."""
    resolved = SWLConfig() if config is None else config
    graph_list = list(graphs)
    if node_features is not None and len(node_features) != len(graph_list):
        raise ValueError("node_features must provide one feature matrix per graph")
    parameters = window_parameters or fit_window_parameters(graph_list, resolved)
    per_graph = [
        _snapshot_features(
            graph, resolved, None if node_features is None else node_features[index], parameters
        )
        for index, graph in enumerate(graph_list)
    ]

    size = len(graph_list)
    distances = np.zeros((size, size), dtype=float)
    total_pairs = size * (size - 1) // 2
    step = max(1, total_pairs // 10)
    done = 0
    for i in range(size):
        for j in range(i + 1, size):
            distance, _matching = _aligned_distance(per_graph[i], per_graph[j], resolved)
            distances[i, j] = distances[j, i] = distance
            done += 1
            if progress and (done % step == 0 or done == total_pairs):
                print(f"SWL: {done}/{total_pairs} graph pairs aligned")
    return distances


def resolve_sigma(reference_distances: np.ndarray, sigma: float | None = DEFAULT_SIGMA) -> float:
    """Use the supplied bandwidth, default 2. Explicit None fits the legacy median."""
    if sigma is not None:
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        return float(sigma)
    matrix = np.asarray(reference_distances, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("reference distances must form a square matrix")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("distances must be finite and non-negative")
    pairs = matrix[np.triu_indices(len(matrix), k=1)]
    positive = pairs[pairs > 0]
    return float(np.median(positive)) if positive.size else 1.0


def kernel_from_distances(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Apply ``exp(-cost^2 / (2 * sigma^2))`` to each cost per stage."""
    bandwidth = resolve_sigma(np.empty((0, 0)), sigma)
    scaled = np.asarray(distances, dtype=float) / bandwidth
    return np.exp(-0.5 * scaled * scaled)


def ta_swl_kernel_matrix(
    graphs: Iterable[Any],
    config: SWLConfig | None = None,
    progress: bool = False,
    *,
    node_features: Sequence[Any] | None = None,
    window_parameters: SWLWindowParameters | None = None,
    sigma: float | None = None,
) -> np.ndarray:
    """Build the Stage-wise WL Gram matrix for a collection of graphs."""
    resolved = SWLConfig() if config is None else config
    distances = ta_swl_distance_matrix(
        graphs, resolved, progress, node_features=node_features, window_parameters=window_parameters
    )
    bandwidth = resolve_sigma(distances, resolved.sigma if sigma is None else sigma)
    return kernel_from_distances(distances, bandwidth)
