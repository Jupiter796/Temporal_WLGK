"""Configuration for the Stage-wise WL kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

#: Source of the categorical labels at each snapshot start.
InitialLabelSource = Literal["auto", "timed-labels", "features", "constant"]

DEFAULT_STAGE_COUNT = 10
GAP_WEIGHT = 0.5
DEFAULT_SIGMA = 2.0


@dataclass(frozen=True)
class SWLConfig:
    """SWL settings with a configurable stage count and overlap."""
    window: float | None = None
    stride: float | None = None
    wl_iterations: int = 2
    beta: float = GAP_WEIGHT
    sigma: float | None = DEFAULT_SIGMA
    normalize: bool = True
    initial_label_source: InitialLabelSource = "auto"
    feature_bins: int = 4
    undirected: bool = True
    dedup_edges: bool = True
    target_window: float | None = None
    num_windows: int | None = None
    overlap: float = 0.25

    def __post_init__(self) -> None:
        for name in ("window", "stride", "target_window", "beta", "sigma"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive when set")
        legacy_grid = self.window is not None or (
            self.target_window is not None and self.num_windows is None
        )
        if legacy_grid:
            if not 0 <= self.overlap < 1:
                raise ValueError("legacy window overlap must be in [0, 1)")
        elif not 0 < self.overlap < 0.5:
            raise ValueError("stage overlap must be in (0, 0.5)")
        if self.num_windows is not None and (
            isinstance(self.num_windows, bool) or not isinstance(self.num_windows, int)
            or self.num_windows < 1
        ):
            raise ValueError("num_windows must be a positive integer")
        if self.stride is not None and self.window is None:
            raise ValueError("legacy stride requires an explicit window")
        if self.window is not None and (self.target_window is not None or self.num_windows is not None):
            raise ValueError("legacy window cannot be combined with target_window or num_windows")
        if self.wl_iterations < 0:
            raise ValueError("wl_iterations must be non-negative")
        if self.feature_bins < 1:
            raise ValueError("feature_bins must be at least 1")
        if self.initial_label_source not in ("auto", "timed-labels", "features", "constant"):
            raise ValueError(
                "initial_label_source must be 'auto', 'timed-labels', 'features' or 'constant'"
            )

    def replace(self, **changes: Any) -> "SWLConfig":
        """Return a copy of the configuration with ``changes`` applied."""
        from dataclasses import replace as _replace

        return _replace(self, **changes)
