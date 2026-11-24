"""Kernel-matrix helpers shared by TDWL, TWL, TA-SWL and the baselines.

The repository used to carry four slightly different copies of the same
normalisation routine (``normalize_kernel_matrix``, ``normalize_gram_matrix``)
and three copies of the positive-semidefiniteness check.  They now live here.
"""

from __future__ import annotations

import numpy as np


def symmetrize(matrix: np.ndarray) -> np.ndarray:
    """Return the symmetric part of ``matrix``."""
    array = np.asarray(matrix, dtype=float)
    return 0.5 * (array + array.T)


def distance_to_rbf(distances: np.ndarray, gamma: float) -> np.ndarray:
    """Return ``exp(-gamma * distances)`` with a zero diagonal.

    Negative distances (which can appear when the entropic objective of the OT
    problem includes the entropy term) are clamped to zero so that the result is
    a valid ``(0, 1]``-valued similarity.
    """
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    array = np.asarray(distances, dtype=float)
    return np.exp(-gamma * np.maximum(array, 0.0))


def normalize_kernel_matrix(kernel: np.ndarray, *, zero_tolerance: float = 1e-12) -> np.ndarray:
    """Scale a kernel matrix so that its diagonal becomes one.

    ``K_norm[i, j] = K[i, j] / sqrt(K[i, i] K[j, j])``, which is the normalised
    kernel used by the TWL/TA-SWL feature maps.  Entries whose normalisation
    factor is zero (a graph with zero self-similarity) are left at zero instead
    of being perturbed by an epsilon, so the off-diagonal values stay exact.
    """
    array = np.asarray(kernel, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("kernel matrix must be square")
    diagonal = np.sqrt(np.abs(np.diag(array)))
    scaling = np.outer(diagonal, diagonal)
    normalized = np.divide(
        array,
        scaling,
        out=np.zeros_like(array),
        where=scaling > zero_tolerance,
    )
    np.fill_diagonal(normalized, 1.0)
    return normalized


def is_positive_semidefinite(kernel: np.ndarray, *, tolerance: float = 1e-8) -> bool:
    """Return whether every eigenvalue of ``kernel`` is non-negative."""
    array = symmetrize(kernel)
    eigenvalues = np.linalg.eigvalsh(array)
    return bool(np.all(eigenvalues >= -tolerance))


def spectral_correction(kernel: np.ndarray, *, tolerance: float = 0.0) -> np.ndarray:
    """Truncate negative eigenvalues of an indefinite kernel matrix.

    This is the spectral correction described in the paper as an alternative to
    learning with an indefinite kernel (e.g. the Krein SVM).
    """
    array = symmetrize(kernel)
    eigenvalues, eigenvectors = np.linalg.eigh(array)
    eigenvalues = np.where(eigenvalues < tolerance, 0.0, eigenvalues)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


def top_k_accuracy(scores: np.ndarray, labels: np.ndarray, k: int = 1) -> float:
    """Return the top-``k`` accuracy of a score matrix (used by few-shot probes)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).reshape(-1)
    if scores.ndim != 2:
        raise ValueError("scores must be two-dimensional")
    k = max(1, min(k, scores.shape[1]))
    top_k = np.argsort(-scores, axis=1)[:, :k]
    hits = np.any(top_k == labels.reshape(-1, 1), axis=1)
    return float(np.mean(hits))
