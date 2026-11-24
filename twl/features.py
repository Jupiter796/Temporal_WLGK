"""Character n-grams and sparse Temporal WL feature maps."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from .config import TWLConfig
from .labels import GraphTemporalLabels, windowed_labels
from .windows import TWLWindowParameters

#: Boundary symbols used when extracting character n-grams.
_NGRAM_PREFIX = "^"
_NGRAM_SUFFIX = "$"


def _ngrams(label: str, n: int) -> Iterator[str]:
    """Yield the character ``n``-grams of a label, padded at both ends."""
    padded = f"{_NGRAM_PREFIX}{label}{_NGRAM_SUFFIX}"
    for start in range(len(padded) - n + 1):
        yield padded[start : start + n]


def ngram_kernel(a: str, b: str, n: int = 3) -> float:
    """Return ``k_ng(a, b) = <phi(a), phi(b)>``.

    ``phi`` is the character ``n``-gram frequency vector of the label, so the
    kernel is ``sum_g c_g(a) c_g(b)`` over the shared n-grams.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    left = _ngram_counts(a, n)
    right = _ngram_counts(b, n)
    if len(right) < len(left):
        left, right = right, left
    return float(
        sum(count * right[gram] for gram, count in left.items() if gram in right)
    )


def _ngram_counts(label: str, n: int) -> Dict[str, int]:
    """Return the ``{n-gram: frequency}`` bag of one label."""
    counts: Dict[str, int] = {}
    for gram in _ngrams(label, n):
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def _feature_matrix(
    per_graph: Sequence[GraphTemporalLabels],
    n: int,
    use_ngram: bool = True,
) -> Tuple[sparse.csr_matrix, List[str]]:
    """Build sparse counts of n-grams or complete labels.

    The vocabulary is collected once over the whole dataset. The returned
    columns are sorted lexicographically, which
    makes the layout independent of the graph order and of the node order.
    With ``use_ngram=False``, each column is a complete label and its count
    implements the graph-level sum of indicator comparisons 1{a == b} over
    refined labels only (h=1,...,H). N-gram mode still includes h=0.
    """
    index: Dict[str, int] = {}
    rows: List[int] = []
    columns: List[int] = []
    data: List[float] = []
    for row, graph_labels in enumerate(per_graph):
        counts: Dict[str, int] = {}
        for label in graph_labels.iter_labels(include_initial=use_ngram):
            if use_ngram:
                for gram in _ngrams(label, n):
                    counts[gram] = counts.get(gram, 0) + 1
            else:
                counts[label] = counts.get(label, 0) + 1
        for gram, count in counts.items():
            position = index.get(gram)
            if position is None:
                position = len(index)
                index[gram] = position
            rows.append(row)
            columns.append(position)
            data.append(float(count))

    vocabulary = list(index)
    matrix = sparse.csr_matrix(
        (np.asarray(data, dtype=float), (np.asarray(rows), np.asarray(columns))),
        shape=(len(per_graph), len(vocabulary)),
    )
    order = sorted(range(len(vocabulary)), key=vocabulary.__getitem__)
    matrix = matrix[:, np.asarray(order, dtype=int)].tocsr()
    return matrix, [vocabulary[position] for position in order]


def ngram_feature_matrix(
    graphs: Iterable[Any],
    config: TWLConfig | None = None,
    *,
    node_features: Sequence[Any] | None = None,
    labels: Sequence[GraphTemporalLabels] | None = None,
    window_parameters: TWLWindowParameters | None = None,
) -> Tuple[sparse.csr_matrix, List[str]]:
    """Return ``(M, vocabulary)``, the configured graph-level feature map.

    Row ``i`` of ``M`` is ``Phi_TWL(G_i) = sum_h sum_i sum_v phi(ell_v^(h,i))``
    over the shared character n-gram vocabulary, so that ``K_TWL = M @ M.T``.
    """
    resolved = TWLConfig() if config is None else config
    graph_list = list(graphs)
    if labels is None:
        per_graph = windowed_labels(
            graph_list, resolved, node_features=node_features, window_parameters=window_parameters
        )
    else:
        per_graph = list(labels)
        if len(per_graph) != len(graph_list):
            raise ValueError("labels must provide one entry per graph")
    return _feature_matrix(per_graph, resolved.ngram, use_ngram=resolved.use_ngram)
