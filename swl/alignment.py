"""Order-preserving alignment and gap costs for Stage-wise WL."""

from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np

from .config import GAP_WEIGHT, SWLConfig
from .features import FeatureMap, _snapshot_distance_matrix

#: Squared distance from a unit-normalized snapshot to the empty snapshot.
DUMMY_DISTANCE = 1.0


def align_snapshots(
    cost_matrix: Any,
    beta: float = GAP_WEIGHT,
    *,
    gap_costs_a: Sequence[float] | None = None,
    gap_costs_b: Sequence[float] | None = None,
) -> Tuple[float, Tuple[Tuple[int, int], ...]]:
    """Return the total alignment cost and the optimal index pairs.

    The gap cost arrays give the squared distances to the empty snapshot.
    The default multiplier ``beta=0.5`` applies to each of those costs,
    including in the first row and column. The 0-based matching is strictly
    increasing in both coordinates. Ties favor matching, then skipping a
    snapshot from the first sequence.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    costs = np.asarray(cost_matrix, dtype=float)
    if costs.ndim != 2:
        raise ValueError("cost_matrix must be two-dimensional")
    num_a, num_b = costs.shape

    gaps_a = (
        np.full(num_a, DUMMY_DISTANCE, dtype=float)
        if gap_costs_a is None
        else np.asarray(gap_costs_a, dtype=float)
    )
    gaps_b = (
        np.full(num_b, DUMMY_DISTANCE, dtype=float)
        if gap_costs_b is None
        else np.asarray(gap_costs_b, dtype=float)
    )
    if gaps_a.shape != (num_a,):
        raise ValueError("gap_costs_a must provide one cost per snapshot of the first sequence")
    if gaps_b.shape != (num_b,):
        raise ValueError("gap_costs_b must provide one cost per snapshot of the second sequence")

    table = np.zeros((num_a + 1, num_b + 1), dtype=float)
    # 0 = match, 1 = gap in the first sequence, 2 = gap in the second sequence.
    choice = np.zeros((num_a + 1, num_b + 1), dtype=np.int8)
    for i in range(1, num_a + 1):
        table[i, 0] = table[i - 1, 0] + beta * gaps_a[i - 1]
        choice[i, 0] = 1
    for j in range(1, num_b + 1):
        table[0, j] = table[0, j - 1] + beta * gaps_b[j - 1]
        choice[0, j] = 2
    for i in range(1, num_a + 1):
        for j in range(1, num_b + 1):
            best = table[i - 1, j - 1] + costs[i - 1, j - 1]
            pick = 0
            gap_first = table[i - 1, j] + beta * gaps_a[i - 1]
            if gap_first < best:
                best = gap_first
                pick = 1
            gap_second = table[i, j - 1] + beta * gaps_b[j - 1]
            if gap_second < best:
                best = gap_second
                pick = 2
            table[i, j] = best
            choice[i, j] = pick

    matching: List[Tuple[int, int]] = []
    i, j = num_a, num_b
    while i > 0 or j > 0:
        pick = int(choice[i, j])
        if pick == 0:
            matching.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif pick == 1:
            i -= 1
        else:
            j -= 1
    matching.reverse()
    return float(table[num_a, num_b]), tuple(matching)


def matching_cost(
    cost_matrix: Any,
    matching: Sequence[Tuple[int, int]],
    beta: float = GAP_WEIGHT,
    *,
    gap_costs_a: Sequence[float] | None = None,
    gap_costs_b: Sequence[float] | None = None,
) -> float:
    """Return the total cost of an explicit matching before division by k."""
    costs = np.asarray(cost_matrix, dtype=float)
    if costs.ndim != 2:
        raise ValueError("cost_matrix must be two-dimensional")
    num_a, num_b = costs.shape
    gaps_a = (
        np.full(num_a, DUMMY_DISTANCE, dtype=float)
        if gap_costs_a is None
        else np.asarray(gap_costs_a, dtype=float)
    )
    gaps_b = (
        np.full(num_b, DUMMY_DISTANCE, dtype=float)
        if gap_costs_b is None
        else np.asarray(gap_costs_b, dtype=float)
    )
    matched_a = [i for i, _ in matching]
    matched_b = [j for _, j in matching]
    if len(set(matched_a)) != len(matched_a) or len(set(matched_b)) != len(matched_b):
        raise ValueError("the matching must pair every snapshot at most once")
    if any(
        matched_a[k] >= matched_a[k + 1] or matched_b[k] >= matched_b[k + 1]
        for k in range(len(matching) - 1)
    ):
        raise ValueError("the matching must be strictly increasing")
    unmatched_a = set(range(num_a)) - set(matched_a)
    unmatched_b = set(range(num_b)) - set(matched_b)
    total = float(sum(costs[i, j] for i, j in matching))
    total += beta * float(sum(gaps_a[i] for i in unmatched_a))
    total += beta * float(sum(gaps_b[j] for j in unmatched_b))
    return total


def _aligned_distance(
    features_a: Sequence[FeatureMap],
    features_b: Sequence[FeatureMap],
    config: SWLConfig,
) -> Tuple[float, Tuple[Tuple[int, int], ...]]:
    """Return the minimum cost per stage and its alignment."""
    costs, self_a, self_b = _snapshot_distance_matrix(
        features_a, features_b, config.normalize
    )
    total, matching = align_snapshots(
        costs, config.beta, gap_costs_a=self_a, gap_costs_b=self_b
    )
    # Both sequences have k stages on the relative grid.
    stage_count = max(len(features_a), len(features_b))
    return (total / stage_count if stage_count else 0.0), matching
