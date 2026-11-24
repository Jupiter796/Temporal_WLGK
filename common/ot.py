from __future__ import annotations

from typing import Sequence

import numpy as np
import ot
import torch

#: Ground metrics supported by :func:`cost_matrix` (forwarded to :func:`ot.dist`).
GroundMetric = str


def _as_numpy(array) -> np.ndarray:
    """Convert NumPy/PyTorch input to a CPU array without implicit CUDA errors."""
    if torch.is_tensor(array):
        return array.detach().cpu().numpy().astype(float, copy=False)
    return np.asarray(array, dtype=float)


def uniform_weights(size: int) -> np.ndarray:
    """Return the uniform probability vector of length ``size``."""
    if size <= 0:
        raise ValueError("size must be positive")
    return np.full(size, 1.0 / size, dtype=float)


def normalize_weights(weights: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return ``weights`` as a non-negative float vector summing to one."""
    array = _as_numpy(weights).reshape(-1)
    if array.size == 0:
        raise ValueError("weights must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("weights must be finite")
    if np.any(array < 0):
        raise ValueError("weights must be non-negative")
    total = array.sum()
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return array / total


def cost_matrix(
    source: np.ndarray,
    target: np.ndarray,
    *,
    metric: GroundMetric = "euclidean",
    device: str | torch.device = "cpu",
) -> np.ndarray | torch.Tensor:
    """Return the pairwise ground cost matrix between two sample sets.
    """
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {resolved_device} was requested but CUDA is unavailable")
    if resolved_device.type == "cuda" and metric in ("euclidean", "sqeuclidean"):
        source_tensor = torch.as_tensor(source, dtype=torch.float64, device=resolved_device)
        target_tensor = torch.as_tensor(target, dtype=torch.float64, device=resolved_device)
        if source_tensor.ndim != 2 or target_tensor.ndim != 2:
            raise ValueError("source and target must be two-dimensional arrays")
        if source_tensor.shape[1] != target_tensor.shape[1]:
            raise ValueError("source and target must have the same feature dimension")
        if metric == "sqeuclidean":
            source_norm = (source_tensor * source_tensor).sum(dim=1, keepdim=True)
            target_norm = (target_tensor * target_tensor).sum(dim=1).unsqueeze(0)
            return (source_norm + target_norm - 2.0 * source_tensor @ target_tensor.T).clamp_min_(0)
        return torch.cdist(source_tensor, target_tensor, p=2)

    source = _as_numpy(source)
    target = _as_numpy(target)
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("source and target must be two-dimensional arrays")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    if metric == "sqeuclidean":
        squared_norms_source = np.sum(source * source, axis=1, keepdims=True)
        squared_norms_target = np.sum(target * target, axis=1, keepdims=True)
        costs = squared_norms_source + squared_norms_target.T - 2.0 * source @ target.T
        return np.maximum(costs, 0.0)
    return ot.dist(source, target, metric=metric)


def _resolve_epsilon(epsilon: float, sinkhorn_lambda: float | None) -> float:
    """Accept the legacy ``sinkhorn_lambda`` spelling of the regularisation strength."""
    if sinkhorn_lambda is not None:
        epsilon = float(sinkhorn_lambda)
    epsilon = float(epsilon)
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return epsilon


def _entropy_of_plan(transport: np.ndarray) -> float:
    """Return ``sum_ij P_ij (log P_ij - 1)`` over the strictly positive entries."""
    positive = transport[transport > 0]
    if positive.size == 0:
        return 0.0
    return float(np.sum(positive * (np.log(positive) - 1.0)))


def wasserstein_distance(
    source: np.ndarray,
    target: np.ndarray,
    *,
    source_weights: Sequence[float] | np.ndarray | None = None,
    target_weights: Sequence[float] | np.ndarray | None = None,
    sinkhorn: bool = False,
    epsilon: float = 1e-2,
    metric: GroundMetric = "euclidean",
    num_iter_max: int = 50,
    method: str = "sinkhorn",
    include_entropy: bool = False,
    sinkhorn_lambda: float | None = None,
    device: str | torch.device = "cpu",
) -> float:
    """Compute an OT distance between two weighted empirical distributions.

    Parameters
    ----------
    source, target:
        Sample matrices of shape ``(n, d)`` and ``(m, d)``.
    source_weights, target_weights:
        Probability vectors of length ``n`` and ``m``.  Uniform weights are used
        when they are omitted.
    sinkhorn:
        Use the entropically regularised Sinkhorn solver instead of exact EMD.
    epsilon:
        Entropy regularisation strength (the paper's ``epsilon``).
    metric:
        Ground metric; ``"sqeuclidean"`` gives the squared Euclidean cost.
    num_iter_max:
        Iteration cap for the Sinkhorn solver.
    method:
        ``"sinkhorn"`` (POT default) or ``"sinkhorn_log"`` (log-domain, more
        stable for small regularisation).
    include_entropy:
        When ``True`` also add the entropic term ``epsilon * sum P (log P - 1)``
        so that the returned value equals the paper's ``W_eps``.  When ``False``
        only the transport cost ``sum P * C`` is returned.
    sinkhorn_lambda:
        Deprecated alias of ``epsilon`` kept for older call sites.
    """
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {resolved_device} was requested but CUDA is unavailable")
    # POT's Sinkhorn implementation supports PyTorch tensors, including CUDA.
    # Its exact EMD solver uses the NumPy backend, so that path stays on CPU.
    use_gpu = resolved_device.type == "cuda" and sinkhorn and metric in ("euclidean", "sqeuclidean")
    if use_gpu:
        source = torch.as_tensor(source, dtype=torch.float64, device=resolved_device)
        target = torch.as_tensor(target, dtype=torch.float64, device=resolved_device)
    else:
        source = _as_numpy(source)
        target = _as_numpy(target)
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("source and target must be two-dimensional arrays")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    if len(source) == 0 or len(target) == 0:
        raise ValueError("source and target must contain at least one sample")

    if use_gpu:
        weights_source = (
            torch.full((len(source),), 1.0 / len(source), dtype=source.dtype, device=resolved_device)
            if source_weights is None
            else torch.as_tensor(source_weights, dtype=source.dtype, device=resolved_device).reshape(-1)
        )
        weights_target = (
            torch.full((len(target),), 1.0 / len(target), dtype=target.dtype, device=resolved_device)
            if target_weights is None
            else torch.as_tensor(target_weights, dtype=target.dtype, device=resolved_device).reshape(-1)
        )
        invalid_weights = (
            not torch.isfinite(weights_source).all()
            or not torch.isfinite(weights_target).all()
            or (weights_source < 0).any()
            or (weights_target < 0).any()
        )
        if invalid_weights:
            raise ValueError("weight vectors must be finite and non-negative")
        if weights_source.sum() <= 0 or weights_target.sum() <= 0:
            raise ValueError("weight vectors must have a positive sum")
        weights_source = weights_source / weights_source.sum()
        weights_target = weights_target / weights_target.sum()
    else:
        weights_source = uniform_weights(len(source)) if source_weights is None else normalize_weights(source_weights)
        weights_target = uniform_weights(len(target)) if target_weights is None else normalize_weights(target_weights)
    if len(weights_source) != len(source) or len(weights_target) != len(target):
        raise ValueError("weight vectors must match the number of samples")

    costs = cost_matrix(source, target, metric=metric, device=resolved_device if use_gpu else "cpu")

    if not sinkhorn:
        return float(ot.emd2(weights_source, weights_target, costs))

    regularisation = _resolve_epsilon(epsilon, sinkhorn_lambda)
    transport = ot.sinkhorn(
        weights_source,
        weights_target,
        costs,
        regularisation,
        method=method,
        numItermax=num_iter_max,
    )
    if torch.is_tensor(transport):
        value = float((transport * costs).sum().item())
    else:
        value = float(np.sum(transport * costs))
    if include_entropy:
        if torch.is_tensor(transport):
            positive = transport[transport > 0]
            entropy = (positive * (positive.log() - 1.0)).sum().item() if positive.numel() else 0.0
            value += regularisation * float(entropy)
        else:
            value += regularisation * _entropy_of_plan(transport)
    return value


def pairwise_wasserstein_distance(
    embeddings: Sequence[np.ndarray],
    *,
    weights: Sequence[Sequence[float]] | None = None,
    sinkhorn: bool = False,
    epsilon: float = 1e-2,
    metric: GroundMetric = "euclidean",
    num_iter_max: int = 50,
    method: str = "sinkhorn",
    include_entropy: bool = False,
    sinkhorn_lambda: float | None = None,
    progress: bool = False,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Return the symmetric pairwise OT-distance matrix of a set of distributions.

    ``weights[k]`` is the probability vector of distribution ``k``; uniform
    weights are used when ``weights`` is omitted.
    """
    n_graphs = len(embeddings)
    if weights is not None and len(weights) != n_graphs:
        raise ValueError("weights must provide one vector per distribution")

    distances = np.zeros((n_graphs, n_graphs), dtype=float)
    for i, source in enumerate(embeddings):
        if progress:
            print(f"pairwise OT {i + 1}/{n_graphs}")
        for j in range(i + 1, n_graphs):
            distances[i, j] = distances[j, i] = wasserstein_distance(
                source,
                embeddings[j],
                source_weights=None if weights is None else weights[i],
                target_weights=None if weights is None else weights[j],
                sinkhorn=sinkhorn,
                epsilon=epsilon,
                metric=metric,
                num_iter_max=num_iter_max,
                method=method,
                include_entropy=include_entropy,
                sinkhorn_lambda=sinkhorn_lambda,
                device=device,
            )
    return distances
