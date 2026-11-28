"""Configuration for the Temporal WL kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

#: Source of the categorical labels at each window start.
InitialLabelSource = Literal["auto", "timed-labels", "features", "constant"]

DEFAULT_STAGE_COUNT = 18
DEFAULT_NUM_BINS = 2


@dataclass(frozen=True)
class TWLConfig:
    """TWL hyperparameters.

    ``num_windows`` and ``num_bins`` set k and delta. Their defaults are
    ``DEFAULT_STAGE_COUNT`` and ``DEFAULT_NUM_BINS``. ``iterations`` is H and
    ``ngram`` is s. The exact-label ablation counts complete labels at
    h=1,...,H. The n-gram feature map includes h=0.
    """

    # --- temporal windowing ------------------------------------
    window: float | None = None
    stride: float | None = None
    bin_size: float | None = None
    num_windows: int | None = None
    overlap: float = 0.48
    # --- temporal WL refinement --------------------------------------
    iterations: int = 1
    # --- n-gram label comparison -------------------------------------
    ngram: int = 10
    # --- kernel construction -----------------------------------------
    normalize: bool = True
    # --- initial labels ``ell_v^(0,i)`` ---------------------------------
    initial_label_source: InitialLabelSource = "auto"
    # --- edge handling ---------------------------------------------------
    undirected: bool = True
    dedup_edges: bool = True
    # --- optional soft label comparison ----------------------------------
    use_ngram: bool = True
    num_bins: int | None = None

    def __post_init__(self) -> None:
        for name in ("window", "stride", "bin_size"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive when set")
        if self.window is not None:
            if not 0 <= self.overlap < 1:
                raise ValueError("absolute window overlap must be in [0, 1)")
        elif not 0 < self.overlap < 0.5:
            raise ValueError("stage overlap must be in (0, 0.5)")
        if self.num_windows is not None and (
            isinstance(self.num_windows, bool) or not isinstance(self.num_windows, int)
            or self.num_windows < 1
        ):
            raise ValueError("num_windows must be a positive integer")
        if self.num_bins is not None and (
            isinstance(self.num_bins, bool) or not isinstance(self.num_bins, int) or self.num_bins < 2
        ):
            raise ValueError("num_bins must be an integer greater than one")
        if self.num_bins is not None and self.bin_size is not None:
            raise ValueError("choose either num_bins or the legacy bin_size")
        if self.stride is not None and self.window is None:
            raise ValueError("legacy stride requires an explicit window")
        if self.window is not None and self.num_windows is not None:
            raise ValueError("legacy window cannot be combined with num_windows")
        if self.iterations < 0:
            raise ValueError("iterations must be non-negative")
        if self.ngram < 1:
            raise ValueError("ngram must be at least 1")
        if self.initial_label_source not in ("auto", "timed-labels", "features", "constant"):
            raise ValueError(
                "initial_label_source must be 'auto', 'timed-labels', 'features' or 'constant'"
            )

    def replace(self, **changes: Any) -> "TWLConfig":
        """Return a copy of the configuration with ``changes`` applied."""
        from dataclasses import replace as _replace

        return _replace(self, **changes)
