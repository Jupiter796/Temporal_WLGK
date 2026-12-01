"""Gram matrix construction for Temporal WL."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from common.kernel import normalize_kernel_matrix

from .config import DEFAULT_NUM_BINS, DEFAULT_STAGE_COUNT, InitialLabelSource, TWLConfig
from .features import _feature_matrix, ngram_feature_matrix, ngram_kernel
from .labels import GraphTemporalLabels, windowed_labels
from .windows import TWLWindowParameters, fit_window_parameters, resolve_window_parameters

__all__ = [
    "DEFAULT_NUM_BINS",
    "DEFAULT_STAGE_COUNT",
    "GraphTemporalLabels",
    "InitialLabelSource",
    "TWLConfig",
    "TWLWindowParameters",
    "fit_window_parameters",
    "ngram_feature_matrix",
    "ngram_kernel",
    "resolve_window_parameters",
    "twl_kernel_matrix",
    "twl_kernel_matrix_from_labels",
    "windowed_labels",
]


def twl_kernel_matrix(
    graphs: Iterable[Any],
    config: TWLConfig | None = None,
    normalize: bool | None = None,
    *,
    node_features: Sequence[Any] | None = None,
    labels: Sequence[GraphTemporalLabels] | None = None,
    window_parameters: TWLWindowParameters | None = None,
) -> np.ndarray:
    """Return the TWL kernel matrix ``K_TWL(G_i, G_j) = <Phi_i, Phi_j>``.

    ``normalize`` overrides ``config.normalize`` when it is not ``None``; the
    normalised kernel ``K_hat[i, j] = K[i, j] / sqrt(K[i, i] K[j, j])`` is the
    paper's default.
    """
    resolved = TWLConfig() if config is None else config
    matrix, _ = ngram_feature_matrix(
        graphs, resolved, node_features=node_features, labels=labels,
        window_parameters=window_parameters,
    )
    if not resolved.use_ngram:
        matrix = matrix[:,1:]
    kernel = np.asarray((matrix @ matrix.T).todense(), dtype=float)
    normalized = resolved.normalize if normalize is None else bool(normalize)
    if normalized:
        empty_rows = np.flatnonzero(np.diag(kernel) == 0) if not resolved.use_ngram else None
        kernel = normalize_kernel_matrix(kernel)
        if empty_rows is not None:
            # The shared normalizer sets every diagonal to one; exact mode
            # must retain zero self-similarity when no refined labels exist.
            kernel[empty_rows, empty_rows] = 0
    return kernel


def twl_kernel_matrix_from_labels(
    labels: Sequence[GraphTemporalLabels],
    config: TWLConfig | None = None,
    normalize: bool | None = None,
) -> np.ndarray:
    """Return the TWL kernel matrix from already computed labels."""
    resolved = TWLConfig() if config is None else config
    matrix, _ = _feature_matrix(list(labels), resolved.ngram, use_ngram=resolved.use_ngram)
    kernel = np.asarray((matrix @ matrix.T).todense(), dtype=float)
    normalized = resolved.normalize if normalize is None else bool(normalize)
    if normalized:
        empty_rows = np.flatnonzero(np.diag(kernel) == 0) if not resolved.use_ngram else None
        kernel = normalize_kernel_matrix(kernel)
        if empty_rows is not None:
            kernel[empty_rows, empty_rows] = 0
    return kernel
