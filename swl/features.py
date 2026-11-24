"""Snapshot WL feature counts and matched-snapshot costs."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .config import SWLConfig
from .snapshots import Snapshot, SWLWindowParameters, build_snapshots

#: Number of hexadecimal characters in each deterministic label code.
CODE_WIDTH = 12

#: A WL feature map associates each (iteration, label) with its count.
FeatureMap = Dict[Tuple[int, str], int]


def _code(label: str) -> str:
    """Return the deterministic, fixed-width code of a label (``HASH``)."""
    return hashlib.sha1(label.encode("utf-8")).hexdigest()[:CODE_WIDTH]


def _refine(parent: str, neighbor_labels: Sequence[str]) -> str:
    """Return the refined WL label of one node in the static snapshot."""
    tokens = ";".join(_code(label) for label in sorted(neighbor_labels))
    return f"{_code(parent)}|{tokens}"


def snapshot_wl_features(snapshot: Snapshot, iterations: int) -> FeatureMap:
    """Return ``phi_WL(G^(i))``: the number of nodes carrying ``(h, label)``.

    The refinement is the classical WL step over the static snapshot
    (``HASH`` of the previous label and the sorted neighbour labels), run for
    ``h = 1..iterations``; the map also contains the initial labels ``h = 0``.
    """
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    labels = list(snapshot.node_labels)
    features: FeatureMap = {}
    for h in range(iterations + 1):
        if h:
            labels = [
                _refine(labels[v], [labels[u] for u in snapshot.adjacency[v]])
                for v in range(snapshot.num_nodes)
            ]
        for label in labels:
            key = (h, label)
            features[key] = features.get(key, 0) + 1
    return features


def wl_kernel(features_a: FeatureMap, features_b: FeatureMap, *, normalize: bool = True) -> float:
    """Return ``K_WL(G, G') = <phi_WL(G), phi_WL(G')>`` (exact label matching)"""
    shared = features_a.keys() & features_b.keys()
    inner = float(sum(features_a[key] * features_b[key] for key in shared))
    if not normalize:
        return inner
    norm_a = math.sqrt(float(sum(value * value for value in features_a.values())))
    norm_b = math.sqrt(float(sum(value * value for value in features_b.values())))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return inner / (norm_a * norm_b)


def _snapshot_distance_matrix(
    features_a: Sequence[FeatureMap],
    features_b: Sequence[FeatureMap],
    normalize: bool,
) -> Tuple[np.ndarray, List[float], List[float]]:
    """Return squared WL distances between snapshots and to the zero map."""
    self_a = [wl_kernel(features, features, normalize=normalize) for features in features_a]
    self_b = [wl_kernel(features, features, normalize=normalize) for features in features_b]
    costs = np.empty((len(features_a), len(features_b)), dtype=float)
    for i, left in enumerate(features_a):
        for j, right in enumerate(features_b):
            distance = self_a[i] + self_b[j] - 2.0 * wl_kernel(left, right, normalize=normalize)
            costs[i, j] = max(distance, 0.0)
    return costs, self_a, self_b


def snapshot_cost_matrix(
    snap_a: Sequence[Snapshot],
    snap_b: Sequence[Snapshot],
    iterations: int,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Return the matched-snapshot cost matrix ``C[i, j] = d_WL(G_i, G'_j)``."""
    features_a = [snapshot_wl_features(snapshot, iterations) for snapshot in snap_a]
    features_b = [snapshot_wl_features(snapshot, iterations) for snapshot in snap_b]
    return _snapshot_distance_matrix(features_a, features_b, normalize)[0]


def _snapshot_features(
    graph: Any,
    config: SWLConfig,
    node_features: Any,
    window_parameters: SWLWindowParameters,
) -> List[FeatureMap]:
    """Return the per-window WL feature maps of one graph."""
    return [
        snapshot_wl_features(snapshot, config.wl_iterations)
        for snapshot in build_snapshots(
            graph, config, node_features=node_features, window_parameters=window_parameters
        )
    ]
