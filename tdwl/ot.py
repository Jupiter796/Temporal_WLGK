"""Distributional comparison of TDWL.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from joblib import Parallel, delayed

from common.ot import cost_matrix, wasserstein_distance
from tdwl.config import TDWLConfig
from tdwl.representation import NodeDistribution


def transportation_cost(
    source: np.ndarray,
    target: np.ndarray,
    *,
    metric: str = "euclidean",
    device: str = "cpu",
) -> np.ndarray | torch.Tensor:
    """Return the pairwise transportation cost matrix C."""
    return cost_matrix(source, target, metric=metric, device=device)


def distribution_distance(
    source: NodeDistribution,
    target: NodeDistribution,
    config: TDWLConfig,
) -> float:
    """Return the transport cost between two weighted node distributions."""
    if source.dimension != target.dimension:
        raise ValueError(
            f"node representations have different dimensions ({source.dimension} vs "
            f"{target.dimension}); all graphs of a dataset must use the same features"
        )
    return wasserstein_distance(
        source.representations,
        target.representations,
        source_weights=source.weights,
        target_weights=target.weights,
        sinkhorn=config.sinkhorn,
        epsilon=config.epsilon,
        metric=config.cost_metric,
        num_iter_max=config.sinkhorn_iterations,
        method=config.sinkhorn_method,
        include_entropy=config.include_entropy,
        device=config.device,
    )


def pairwise_distances(
    distributions: Sequence[NodeDistribution],
    config: TDWLConfig,
) -> np.ndarray:
    """Return costs for all pairs, including the Sinkhorn self-transport costs."""
    count = len(distributions)
    distances = np.zeros((count, count), dtype=float)

    def compute_row(i: int) -> tuple[int, int, np.ndarray]:
        source = distributions[i]
        first = i if config.sinkhorn else i + 1
        row = np.fromiter(
            (distribution_distance(source, distributions[j], config) for j in range(first, count)),
            dtype=float,
            count=count - first,
        )
        return i, first, row

    row_indices = range(count)
    if config.n_jobs == 1 or count < 2:
        rows = map(compute_row, row_indices)
    else:
        rows = Parallel(
            n_jobs=config.n_jobs, backend="threading", return_as="generator_unordered",
        )(delayed(compute_row)(i) for i in row_indices)

    for completed, (i, first, row) in enumerate(rows, start=1):
        distances[i, first:] = row
        distances[first:, i] = row
        if config.progress:
            print(f"TDWL transport {completed}/{count}")
    return distances
