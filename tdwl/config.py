"""Configuration for the Temporal Distributional Weisfeiler-Lehman kernel.

``iterations`` and ``time_dim`` are H and d_t in Section 6. The message and
self-state coefficients are both one half by default. ``rho`` is the existing
name for the degree exponent kappa. The Sinkhorn plan uses Euclidean costs and
``epsilon`` regularization. ``gamma`` is the Gaussian coefficient on the
squared cost of this plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

#: ``"edges"`` uses total temporal degree. ``"neighbors"`` sums distinct
ActivityMode = Literal["edges", "neighbors"]

#: Node-feature source for a temporal graph.
FeatureSource = Literal["auto", "time-indicator", "matrix", "degree", "constant"]


@dataclass(frozen=True)
class TDWLConfig:
    """Hyperparameters and switches of the TDWL kernel."""
    iterations: int = 2
    alpha: float = 0.5
    beta: float = 0.5
    undirected: bool = True
    time_dim: int = 6
    relative_time: bool = True
    activity_mode: ActivityMode = "edges"
    eta: float = 0.1
    rho: float = 0.5
    cost_metric: str = "euclidean"
    epsilon: float = 1.0
    sinkhorn: bool = False
    sinkhorn_iterations: int = 2000
    sinkhorn_method: str = "sinkhorn"
    include_entropy: bool = False
    gamma: float = 0.5
    feature_source: FeatureSource = "auto"
    feature_dim: int = 105
    device: str = "cpu"
    dedup_edges: bool = True
    progress: bool = False
    n_jobs: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, int) or self.n_jobs == 0:
            raise ValueError("n_jobs must be a non-zero integer")
        if self.iterations < 0:
            raise ValueError("iterations must be non-negative")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        if self.time_dim <= 0:
            raise ValueError("time_dim must be positive")
        if self.eta <= 0:
            raise ValueError("eta must be positive (it is an additive smoothing constant)")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.sinkhorn_iterations <= 0:
            raise ValueError("sinkhorn_iterations must be positive")
        if self.sinkhorn_method not in ("sinkhorn", "sinkhorn_log"):
            raise ValueError("sinkhorn_method must be 'sinkhorn' or 'sinkhorn_log'")
        if self.gamma < 0:
            raise ValueError("gamma must be non-negative")
        if self.activity_mode not in ("edges", "neighbors"):
            raise ValueError("activity_mode must be 'edges' or 'neighbors'")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        try:
            device = torch.device(self.device)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"invalid torch device: {self.device!r}") from error
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"device={self.device!r} was requested, but this PyTorch installation "
                "cannot access CUDA; install a CUDA-enabled PyTorch build and verify the GPU driver"
            )
        if (
            device.type == "cuda"
            and device.index is not None
            and device.index >= torch.cuda.device_count()
        ):
            raise RuntimeError(
                f"CUDA device index {device.index} was requested, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are visible"
            )

    def replace(self, **changes) -> "TDWLConfig":
        """Return a copy of the configuration with ``changes`` applied."""
        from dataclasses import replace as _replace

        return _replace(self, **changes)
