"""Temporal windows and relative time bins for Temporal WL."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence, Tuple

import numpy as np

from common.temporal import dedup_undirected, max_timestamp, min_timestamp, normalize_edges, time_bin

from .config import DEFAULT_NUM_BINS, DEFAULT_STAGE_COUNT, TWLConfig


@dataclass(frozen=True)
class TWLWindowParameters:
    """Resolved stage and bin settings shared by graphs in a comparison."""

    max_lifespan: float | None
    target_window: float | None
    num_windows: int | None
    overlap: float
    reference_window_duration: float | None
    bin_size: float | None
    window: float | None = None
    stride: float | None = None
    num_bins: int | None = DEFAULT_NUM_BINS

    def graph_window_parameters(self, lifespan: float) -> Tuple[float, float, int | float]:
        """Return this graph's duration, stride and bin count or explicit width."""
        bins = self.bin_size if self.bin_size is not None else self.num_bins
        assert bins is not None
        if self.window is not None:
            return self.window, float(self.stride), bins
        assert self.num_windows is not None
        duration = lifespan / (self.num_windows - (self.num_windows - 1) * self.overlap)
        return duration, (1 - self.overlap) * duration, bins


def _graph_edges(graph: Any) -> List[Tuple[int, int, float]]:
    edges = normalize_edges(getattr(graph, "edges", ()))
    if any(not math.isfinite(t) for _, _, t in edges):
        raise ValueError("timestamps must be finite")
    return edges


def _lifespan(graph: Any) -> float:
    edges = _graph_edges(graph)
    return float(max_timestamp(edges) - min_timestamp(edges)) if edges else 0.0


def fit_window_parameters(
    reference_graphs: Iterable[Any],
    config: TWLConfig | None = None,
) -> TWLWindowParameters:
    """Resolve k, rho and delta. A legacy target duration fits k on reference graphs.

    The actual duration of each graph is span(G) / (k - (k-1)*rho).
    """
    resolved = TWLConfig() if config is None else config
    maximum = None
    target = resolved.target_window
    count = resolved.num_windows or DEFAULT_STAGE_COUNT
    duration = stride = None
    if resolved.window is not None:
        duration = float(resolved.window)
        stride = resolved.stride or (1 - resolved.overlap) * duration
        count = None
    elif target is not None:
        spans = [_lifespan(graph) for graph in reference_graphs]
        maximum = max(spans, default=0.0)
        count = 1 + math.ceil(max(0.0, maximum - target) / ((1 - resolved.overlap) * target))
        duration = float(np.median(spans)) / (count - (count - 1) * resolved.overlap) if spans else 0.0
    bin_size = None if resolved.bin_size is None else resolved.bin_size * resolved.bin_scale
    return TWLWindowParameters(
        max_lifespan=maximum, target_window=target, num_windows=count,
        overlap=resolved.overlap, reference_window_duration=duration, bin_size=bin_size,
        window=resolved.window, stride=stride,
        num_bins=(resolved.num_bins or DEFAULT_NUM_BINS) if bin_size is None else None,
    )


def resolve_window_parameters(
    t_max: float,
    config: TWLConfig | None = None,
) -> Tuple[float, float, int | float]:
    """Return the duration, stride and bin count or width for one lifespan."""
    from types import SimpleNamespace

    if not math.isfinite(t_max) or t_max < 0:
        raise ValueError("reference lifespan must be finite and non-negative")
    reference = SimpleNamespace(edges=[(0, 0, 0.0), (0, 0, t_max)])
    return fit_window_parameters([reference], config).graph_window_parameters(t_max)


def _prepare_edges(graph: Any, config: TWLConfig) -> List[Tuple[int, int, float]]:
    """Return the graph's edges chronologically, mirrored copies removed."""
    edges = _graph_edges(graph)
    if config.dedup_edges:
        edges = dedup_undirected(edges)
    return sorted(edges, key=lambda edge: (edge[2], edge[0], edge[1]))


def _window_neighborhoods(
    window_edges: Sequence[Tuple[int, int, float]],
    window_start: float,
    window_duration: float,
    num_nodes: int,
    *,
    num_bins: int | None,
    bin_size: float | None,
    undirected: bool,
) -> List[List[Tuple[int, float, int]]]:
    """Collect neighbor IDs, original timestamps and local time bins."""
    neighborhoods: List[List[Tuple[int, float, int]]] = [[] for _ in range(num_nodes)]
    for u, v, t in window_edges:
        if bin_size is None:
            assert num_bins is not None
            t_hat = math.floor(num_bins * (t - window_start) / (window_duration + 1))
            t_hat = min(max(t_hat, 0), num_bins - 1)
        else:
            t_hat = time_bin(t, window_start, bin_size)
        neighborhoods[v].append((u, t, t_hat))
        if undirected and u != v:
            neighborhoods[u].append((v, t, t_hat))
    return neighborhoods
