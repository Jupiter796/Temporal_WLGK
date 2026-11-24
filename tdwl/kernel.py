"""Gaussian TDWL kernel on the transport cost between node distributions."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import torch

from tdwl.config import TDWLConfig
from tdwl.ot import pairwise_distances
from tdwl.representation import NodeDistribution, embed_graph, embed_graphs


def kernel_from_distances(distances: np.ndarray, config: TDWLConfig) -> np.ndarray:
    """Apply exp(-gamma * D^2) with D equal to the plan's transport cost."""
    values = np.asarray(distances, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("TDWL transport costs must be finite")
    # Explicit full-objective mode retains the legacy similarity for those costs.
    if config.sinkhorn and config.include_entropy:
        exponent = config.gamma * values
    else:
        exponent = np.square(np.sqrt(config.gamma) * values)
    kernel = np.exp(-exponent)
    if not np.isfinite(kernel).all():
        raise ValueError("non-finite TDWL kernel; reduce gamma or inspect OT costs")
    return np.asarray(kernel, dtype=float)


def kernel_from_distributions(
    distributions: Sequence[NodeDistribution],
    config: TDWLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(K, D)`` for a sequence of precomputed node distributions."""
    distances = pairwise_distances(distributions, config)
    kernel = kernel_from_distances(distances, config)
    return kernel, distances


def tdwl_kernel_matrix(
    graphs: Iterable[Any],
    config: TDWLConfig | None = None,
    *,
    feature_matrices: Sequence[np.ndarray | torch.Tensor] | None = None,
    return_distributions: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[NodeDistribution]]:
    """Compute the TDWL kernel matrix of a dataset of temporal graphs.

    Parameters
    ----------
    graphs:
        Temporal graphs exposing ``edges`` and either ``get_num_nodes()`` or
        ``num_nodes``.
    config:
        :class:`tdwl.config.TDWLConfig`; the paper defaults are used when omitted.
    feature_matrices:
        Optional dense node-feature matrices, one per graph, for datasets with
        continuous node attributes.
    return_distributions:
        When ``True`` the per-graph node distributions are returned as a third
        value, which avoids recomputing them for downstream analysis.

    Returns
    -------
    ``(kernel, distances)`` or ``(kernel, distances, distributions)``.
    """
    resolved = TDWLConfig() if config is None else config
    distributions = embed_graphs(graphs, resolved, feature_matrices=feature_matrices)
    kernel, distances = kernel_from_distributions(distributions, resolved)
    if return_distributions:
        return kernel, distances, distributions
    return kernel, distances


def tdwl_embeddings(
    graphs: Iterable[Any],
    config: TDWLConfig | None = None,
    *,
    feature_matrices: Sequence[np.ndarray | torch.Tensor] | None = None,
) -> list[NodeDistribution]:
    """Return the activity-aware node distributions of a dataset."""
    resolved = TDWLConfig() if config is None else config
    return embed_graphs(graphs, resolved, feature_matrices=feature_matrices)


def embed_one_graph(graph: Any, config: TDWLConfig | None = None, **kwargs) -> NodeDistribution:
    """Convenience wrapper returning the distribution of a single graph."""
    resolved = TDWLConfig() if config is None else config
    return embed_graph(graph, resolved, **kwargs)
