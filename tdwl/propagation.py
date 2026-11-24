"""Chronological node embedding propagation."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

from common.temporal import (
    dedup_undirected,
    group_edges_by_time,
    infer_num_nodes,
    normalize_edges,
)


@dataclass(frozen=True)
class TemporalIndex:
    """Chronology-ordered tensor index of the temporal neighbourhoods.

    Attributes
    ----------
    num_nodes:
        Number of nodes of the graph.
    timestamps:
        The distinct timestamps in increasing order (``T`` values).
    active_nodes:
        ``active_nodes[t]`` holds the node ids that have a non-empty
        neighbourhood at ``timestamps[t]``.
    neighbor_index:
        Sender node IDs of the incoming messages at each timestamp.
    neighbor_group:
        Group id of every entry of ``neighbor_index`` (into ``active_nodes[t]``).
    group_sizes:
        Number of messages received by each active node at a timestamp.
    flat_nodes / flat_time / flat_counts:
        Active nodes, their timestamp indices and their distinct-neighbour
        counts for inspection helpers.
    activity_neighbors:
        Sum of distinct neighbour counts over timestamps.
    activity_edges:
        Number of (de-duplicated) temporal edges incident to each node.
    """

    num_nodes: int
    timestamps: tuple[float, ...]
    active_nodes: tuple[torch.Tensor, ...]
    neighbor_index: tuple[torch.Tensor, ...]
    neighbor_group: tuple[torch.Tensor, ...]
    group_sizes: tuple[torch.Tensor, ...]
    flat_nodes: torch.Tensor
    flat_time: torch.Tensor
    flat_counts: torch.Tensor
    activity_neighbors: torch.Tensor
    activity_edges: torch.Tensor
    num_interactions: int

    @property
    def num_timestamps(self) -> int:
        return len(self.timestamps)

    @property
    def device(self) -> torch.device:
        return self.flat_nodes.device


def build_temporal_index(
    edges: Iterable[Any],
    *,
    num_nodes: int | None = None,
    undirected: bool = True,
    dedup: bool = True,
    device: str | torch.device = "cpu",
) -> TemporalIndex:
    """Materialise the chronological temporal-neighbourhood index of a graph."""
    prepared = dedup_undirected(edges) if dedup else normalize_edges(edges)
    if any(not math.isfinite(t) for _, _, t in prepared):
        raise ValueError("timestamps must be finite")
    inferred = infer_num_nodes(prepared)
    if num_nodes is None:
        num_nodes = inferred
    elif num_nodes < inferred:
        raise ValueError(
            f"num_nodes={num_nodes} is smaller than the largest endpoint present ({inferred - 1})"
        )

    timestamps: list[float] = []
    active_nodes: list[torch.Tensor] = []
    neighbor_index: list[torch.Tensor] = []
    neighbor_group: list[torch.Tensor] = []
    group_sizes: list[torch.Tensor] = []
    flat_nodes: list[int] = []
    flat_time: list[int] = []
    flat_counts: list[int] = []

    for time_id, (timestamp, interactions) in enumerate(group_edges_by_time(prepared).items()):
        per_node = defaultdict(list)
        for u, v in interactions:
            per_node[v].append(u)
            if undirected:
                per_node[u].append(v)

        nodes = sorted(per_node)
        lengths: list[int] = []
        flat_neighbors: list[int] = []
        groups: list[int] = []
        for group_id, node in enumerate(nodes):
            neighbors = sorted(per_node[node])
            lengths.append(len(neighbors))
            flat_neighbors.extend(neighbors)
            groups.extend([group_id] * len(neighbors))
            flat_nodes.append(node)
            flat_time.append(time_id)
            flat_counts.append(len(set(neighbors)))

        timestamps.append(timestamp)
        active_nodes.append(torch.tensor(nodes, dtype=torch.long, device=device))
        neighbor_index.append(torch.tensor(flat_neighbors, dtype=torch.long, device=device))
        neighbor_group.append(torch.tensor(groups, dtype=torch.long, device=device))
        group_sizes.append(torch.tensor(lengths, dtype=torch.long, device=device))

    flat_nodes_tensor = torch.tensor(flat_nodes, dtype=torch.long, device=device)
    flat_counts_tensor = torch.tensor(flat_counts, dtype=torch.long, device=device)
    activity_neighbors = segment_sum(num_nodes, flat_nodes_tensor, flat_counts_tensor)

    endpoints = torch.tensor(
        [endpoint for u, v, _ in prepared for endpoint in (u, v)],
        dtype=torch.long,
        device=device,
    )
    activity_edges = segment_sum(num_nodes, endpoints, torch.ones_like(endpoints))

    return TemporalIndex(
        num_nodes=num_nodes,
        timestamps=tuple(timestamps),
        active_nodes=tuple(active_nodes),
        neighbor_index=tuple(neighbor_index),
        neighbor_group=tuple(neighbor_group),
        group_sizes=tuple(group_sizes),
        flat_nodes=flat_nodes_tensor,
        flat_time=torch.tensor(flat_time, dtype=torch.long, device=device),
        flat_counts=flat_counts_tensor,
        activity_neighbors=activity_neighbors,
        activity_edges=activity_edges,
        num_interactions=len(prepared),
    )


def time_encoding(
    timestamps: Sequence[float],
    *,
    time_dim: int,
    reference: float | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the fixed cosine encodings of Section 6."""
    if time_dim <= 0:
        raise ValueError("time_dim must be positive")
    offsets = list(timestamps) if reference is None else [t - reference for t in timestamps]
    times = torch.tensor(offsets, dtype=dtype, device=device).unsqueeze(1)
    scale = math.sqrt(time_dim)
    frequency_indices = torch.arange(time_dim, dtype=dtype, device=device)
    frequencies = scale ** (-frequency_indices / scale)
    return torch.cos(times * frequencies)


def segment_sum(size: int, index: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Accumulate ``source`` rows into ``index`` groups, returning a dense result."""
    target = source.new_zeros((size, source.shape[1]) if source.dim() > 1 else (size,))
    if index.numel() > 0:
        target.index_put_((index,), source, accumulate=True)
    return target


def propagate_once(
    states: torch.Tensor,
    index: TemporalIndex,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    time_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one chronological sweep over the given states."""
    _validate_inputs(states, index, time_features)
    if time_features is not None and time_features.shape[1] > states.shape[1]:
        raise ValueError("states must contain the time block when time_features are supplied")
    current = states.clone()
    _sweep(current, index, alpha, beta, time_features)
    return current


def _validate_inputs(
    states: torch.Tensor, index: TemporalIndex, time_features: torch.Tensor | None,
) -> None:
    if states.ndim != 2:
        raise ValueError("states must be a two-dimensional node-feature matrix")
    if states.shape[0] != index.num_nodes:
        raise ValueError(
            f"states has {states.shape[0]} rows but the index was built for {index.num_nodes} nodes"
        )
    if time_features is not None and (
        time_features.ndim != 2 or time_features.shape[0] != index.num_timestamps
        or time_features.shape[1] == 0
    ):
        raise ValueError("time_features must provide one nonempty vector per timestamp")


def _sweep(
    current: torch.Tensor, index: TemporalIndex, alpha: float, beta: float,
    time_features: torch.Tensor | None,
) -> None:
    time_dim = 0 if time_features is None else time_features.shape[1]
    for time_id, active in enumerate(index.active_nodes):
        if active.numel() == 0:
            continue
        previous = current[active]
        totals = segment_sum(
            active.numel(), index.neighbor_group[time_id], current[index.neighbor_index[time_id]],
        )
        means = totals / index.group_sizes[time_id].unsqueeze(1).to(totals.dtype)
        if time_features is not None:
            # The same e_t is in every message, so its contribution can be added to the mean.
            means[:, -time_dim:] = 0.5 * (means[:, -time_dim:] + time_features[time_id])
        current[active] = beta * previous + alpha * means


def temporal_wl_propagation(
    states: torch.Tensor,
    index: TemporalIndex,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    iterations: int = 3,
    time_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initialize and run the TDWL propagation from the node attributes."""
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    _validate_inputs(states, index, time_features)
    if time_features is not None:
        zeros = states.new_zeros((index.num_nodes, time_features.shape[1]))
        current = torch.cat((states, zeros), dim=1)
    else:
        current = states.clone() if iterations else states
    for _ in range(iterations):
        _sweep(current, index, alpha, beta, time_features)
    return current


def propagate_graph(
    edges: Iterable[Any],
    states: torch.Tensor,
    *,
    num_nodes: int | None = None,
    undirected: bool = True,
    dedup: bool = True,
    alpha: float = 0.5,
    beta: float = 0.5,
    iterations: int = 3,
    device: str | torch.device = "cpu",
    time_dim: int | None = None,
    relative_time: bool = True,
) -> tuple[torch.Tensor, TemporalIndex]:
    """Build the index and propagate, with a time block when time_dim is supplied."""
    index = build_temporal_index(
        edges,
        num_nodes=num_nodes if num_nodes is not None else states.shape[0],
        undirected=undirected,
        dedup=dedup,
        device=device,
    )
    states = states.to(index.device)
    time_features = None
    if time_dim is not None:
        reference = index.timestamps[0] if relative_time and index.timestamps else None
        time_features = time_encoding(
            index.timestamps, time_dim=time_dim, reference=reference, device=index.device, dtype=states.dtype,
        )
    propagated = temporal_wl_propagation(
        states, index, alpha=alpha, beta=beta, iterations=iterations, time_features=time_features,
    )
    return propagated, index


def activity_counts(index: TemporalIndex, mode: str = "neighbors") -> torch.Tensor:
    """Return the node activity ``a_v`` for the selected counting convention."""
    if mode == "neighbors":
        return index.activity_neighbors.to(torch.float64)
    if mode == "edges":
        return index.activity_edges.to(torch.float64)
    raise ValueError("mode must be 'neighbors' or 'edges'")


def interaction_times(index: TemporalIndex, num_nodes: int | None = None) -> Sequence[Sequence[float]]:
    """Return, for every node, the timestamps at which it is active."""
    node_count = index.num_nodes if num_nodes is None else num_nodes
    per_node: list[list[float]] = [[] for _ in range(node_count)]
    for time_id, active in enumerate(index.active_nodes):
        timestamp = index.timestamps[time_id]
        for node in active.tolist():
            per_node[node].append(timestamp)
    return per_node
