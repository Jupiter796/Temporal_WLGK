"""Temporal Distributional Weisfeiler-Lehman (TDWL) kernel.

Section 6 uses chronological propagation of joint attribute and time states,
degree-weighted node distributions and a Gaussian RBF of the transport cost.

Typical use::

    from tdwl import TDWLConfig, tdwl_kernel_matrix

    kernel, distances = tdwl_kernel_matrix(graphs, TDWLConfig(gamma=0.1))
"""

from tdwl.config import TDWLConfig
from tdwl.features import (
    constant_features,
    degree_features,
    matrix_features,
    resolve_initial_features,
    time_indicator_features,
)
from tdwl.kernel import (
    embed_one_graph,
    kernel_from_distances,
    kernel_from_distributions,
    tdwl_embeddings,
    tdwl_kernel_matrix,
)
from tdwl.ot import distribution_distance, pairwise_distances, transportation_cost
from tdwl.propagation import (
    TemporalIndex,
    activity_counts,
    build_temporal_index,
    propagate_graph,
    propagate_once,
    temporal_wl_propagation,
    time_encoding,
)
from tdwl.representation import (
    NodeDistribution,
    activity_weights,
    embed_graph,
    embed_graphs,
    temporal_profile,
)

__all__ = [
    "NodeDistribution",
    "TDWLConfig",
    "TemporalIndex",
    "activity_counts",
    "activity_weights",
    "build_temporal_index",
    "constant_features",
    "degree_features",
    "distribution_distance",
    "embed_graph",
    "embed_graphs",
    "embed_one_graph",
    "kernel_from_distances",
    "kernel_from_distributions",
    "matrix_features",
    "pairwise_distances",
    "propagate_graph",
    "propagate_once",
    "resolve_initial_features",
    "tdwl_embeddings",
    "tdwl_kernel_matrix",
    "temporal_profile",
    "temporal_wl_propagation",
    "time_encoding",
    "time_indicator_features",
    "transportation_cost",
]
