"""Weighted distributions over the final propagated node states of Section 6.

The embedding z_v is the final joint state q_v^(H). Each node has probability
mass proportional to (deg_v + eta)^kappa, using its total temporal degree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from tdwl.config import TDWLConfig
from tdwl.features import resolve_initial_features
from tdwl.propagation import (
    TemporalIndex,
    activity_counts,
    build_temporal_index,
    segment_sum,
    temporal_wl_propagation,
    time_encoding,
)


@dataclass(frozen=True)
class NodeDistribution:
    """Weighted empirical distribution of one temporal graph.

    Attributes
    ----------
    representations:
        Final ``z_v`` for each node, shape ``(|V|, d_v + d_t)``.
    weights:
        ``w_v``, a probability vector summing to one.
    activity:
        Temporal activity used to assign the weights, normally total degree.
    num_nodes:
        ``|V_i|``.
    """

    representations: np.ndarray
    weights: np.ndarray
    activity: np.ndarray
    num_nodes: int

    @property
    def dimension(self) -> int:
        return int(self.representations.shape[1])


def temporal_profile(
    index: TemporalIndex,
    time_features: torch.Tensor,
) -> torch.Tensor:
    """Compute the legacy time-profile statistic for inspection."""
    if time_features.shape[0] != index.num_timestamps:
        raise ValueError(
            f"time_features has {time_features.shape[0]} rows but the graph has "
            f"{index.num_timestamps} timestamps"
        )
    weighted = time_features[index.flat_time] * index.flat_counts.unsqueeze(1).to(time_features.dtype)
    totals = segment_sum(index.num_nodes, index.flat_nodes, weighted)
    denominator = index.activity_neighbors.clamp(min=1).unsqueeze(1).to(time_features.dtype)
    return totals / denominator


def activity_weights(activity: torch.Tensor, *, eta: float = 0.1, rho: float = 0.5) -> torch.Tensor:
    """Return the smoothed probability masses using rho as Section 6's kappa."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    scaled = (activity.to(torch.float64) + eta).pow(rho)
    total = scaled.sum()
    if total <= 0:  # pragma: no cover - impossible for eta > 0
        raise ValueError("activity weights sum to zero")
    return scaled / total


def embed_index(
    index: TemporalIndex,
    initial_states: torch.Tensor,
    config: TDWLConfig,
) -> NodeDistribution:
    """Propagate the attributes and time block jointly and assign node weights."""
    reference = index.timestamps[0] if (config.relative_time and index.timestamps) else None
    time_features = time_encoding(
        index.timestamps,
        time_dim=config.time_dim,
        reference=reference,
        device=initial_states.device,
        dtype=initial_states.dtype,
    )
    representations = temporal_wl_propagation(
        initial_states,
        index,
        alpha=config.alpha,
        beta=config.beta,
        iterations=config.iterations,
        time_features=time_features,
    )

    activity = activity_counts(index, config.activity_mode)
    weights = activity_weights(activity, eta=config.eta, rho=config.rho)

    return NodeDistribution(
        representations=representations.detach().cpu().numpy().astype(np.float64),
        weights=weights.detach().cpu().numpy().astype(np.float64),
        activity=activity.detach().cpu().numpy().astype(np.float64),
        num_nodes=index.num_nodes,
    )


def embed_graph(
    graph: Any,
    config: TDWLConfig,
    *,
    feature_matrix: np.ndarray | torch.Tensor | None = None,
    num_nodes: int | None = None,
) -> NodeDistribution:
    """Return the activity-aware node distribution of one temporal graph."""
    edges = list(graph["edges"]) if isinstance(graph, Mapping) else list(graph.edges)
    node_count = num_nodes
    if node_count is None:
        if isinstance(graph, Mapping):
            node_count = graph.get("num_nodes")
        elif hasattr(graph, "get_num_nodes"):
            node_count = int(graph.get_num_nodes())
        elif hasattr(graph, "num_nodes"):
            node_count = int(graph.num_nodes)

    index = build_temporal_index(
        edges,
        num_nodes=node_count,
        undirected=config.undirected,
        dedup=config.dedup_edges,
        device=config.device,
    )
    initial_states = resolve_initial_features(graph, config, feature_matrix, degrees=index.activity_edges)
    initial_states = initial_states.to(device=index.device)
    return embed_index(index, initial_states, config)


def embed_graphs(
    graphs: Iterable[Any],
    config: TDWLConfig,
    *,
    feature_matrices: Sequence[np.ndarray | torch.Tensor] | None = None,
) -> list[NodeDistribution]:
    """Return one :class:`NodeDistribution` per temporal graph."""
    graph_list = list(graphs)
    if feature_matrices is not None and len(feature_matrices) != len(graph_list):
        raise ValueError("one feature matrix is required per graph")
    distributions: list[NodeDistribution] = []
    for position, graph in enumerate(graph_list):
        if config.progress:
            print(f"TDWL embedding {position + 1}/{len(graph_list)}")
        matrix = None if feature_matrices is None else feature_matrices[position]
        distributions.append(embed_graph(graph, config, feature_matrix=matrix))
    return distributions
