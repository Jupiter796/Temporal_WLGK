"""Read temporal TU datasets and generated edge lists for classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.temporal_graph import TemporalEdge, TemporalGraph, TemporalGraphStream, from_edgelist


@dataclass
class GraphDataset:
    graphs: list[TemporalGraph | TemporalGraphStream]
    labels: np.ndarray
    features: list[np.ndarray] | None = None
    feature_time_resolution: int = 1


def _load_features(path: Path, node_count: int | None = None) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or min(values.shape) == 0 or values.dtype.kind not in "biuf":
        raise ValueError(f"Expected a nonempty numeric node-feature matrix in {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite node features in {path}")
    if node_count is not None and len(values) != node_count:
        raise ValueError(f"{path} has {len(values)} feature rows for {node_count} nodes")
    return values


def load_tu_dataset(directory: Path, feature_dir: Path | None = None) -> GraphDataset:
    """Load a TU dataset with one timestamp per edge and optional timed node labels."""
    directory = directory.resolve()
    prefix = directory.name

    def read_rows(suffix: str) -> list[str]:
        path = directory / f"{prefix}_{suffix}.txt"
        return path.read_text(encoding="utf-8-sig").splitlines()

    labels = np.array([row.strip() for row in read_rows("graph_labels")])
    node_graphs = [int(row) - 1 for row in read_rows("graph_indicator")]
    if not len(labels) or set(node_graphs) != set(range(len(labels))):
        raise ValueError("TU graph indicators must identify every graph in the graph-label file")

    timed_path = directory / f"{prefix}_node_labels.txt"
    has_timed_labels = timed_path.is_file()
    node_records = [[] for _ in labels]
    if has_timed_labels:
        rows = read_rows("node_labels")
        if len(rows) != len(node_graphs):
            raise ValueError("Expected one timed-node-label row per global node")
    else:
        rows = [""] * len(node_graphs)

    local_ids = []
    for graph_id, row in zip(node_graphs, rows):
        parts = row.split(",") if row.strip() else []
        if len(parts) % 2:
            raise ValueError("Timed node labels must contain timestamp/label pairs")
        local_ids.append(len(node_records[graph_id]))
        records = [(float(parts[i]), int(parts[i + 1])) for i in range(0, len(parts), 2)]
        node_records[graph_id].append(records)

    time_suffix = "edge_labels" if (directory / f"{prefix}_edge_labels.txt").is_file() else "edge_attributes"
    adjacency, timestamps = read_rows("A"), read_rows(time_suffix)
    if len(adjacency) != len(timestamps):
        raise ValueError("Expected one timestamp for every TU adjacency row")

    edges = [[] for _ in labels]
    for row, timestamp in zip(adjacency, timestamps):
        source, target = (int(value) - 1 for value in row.split(","))
        if not (0 <= source < len(node_graphs) and 0 <= target < len(node_graphs)):
            raise ValueError(f"TU edge endpoint out of range in row {row!r}")
        graph_id = node_graphs[source]
        if node_graphs[target] != graph_id:
            raise ValueError(f"TU edge joins different graphs in row {row!r}")
        time = float(timestamp)
        if not np.isfinite(time):
            raise ValueError(f"Nonfinite TU edge timestamp {timestamp!r}")
        edges[graph_id].append(TemporalEdge(local_ids[source], local_ids[target], time))

    graphs = [
        TemporalGraphStream(
            label=label,
            edges=graph_edges,
            timed_node_labels=records if has_timed_labels else None,
            static_node_labels=None if has_timed_labels else [0] * len(records),
        )
        for label, graph_edges, records in zip(labels, edges, node_records)
    ]
    features = None
    if feature_dir is not None:
        features = [
            _load_features(feature_dir / f"{index}_feat.npy", graph.get_num_nodes())
            for index, graph in enumerate(graphs, start=1)
        ]
    return GraphDataset(graphs, labels, features)


def _feature_time_resolution(directory: Path) -> int:
    metadata = directory / "metadata.txt"
    if metadata.is_file():
        for row in metadata.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = row.partition(":")
            if key.strip() in {"time_resolution", "time_resolution_bins_per_unit"}:
                resolution = int(value)
                if resolution < 1:
                    raise ValueError(f"Invalid feature time resolution in {metadata}")
                return resolution
    return 1


def load_generated_data(directory: Path, first_id: int | None = None) -> GraphDataset:
    """Load consecutive numbered edge/feature pairs in the order of labels.npy."""
    labels = np.load(directory / "labels.npy", allow_pickle=False)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("labels.npy must contain a nonempty one-dimensional label vector")
    if first_id is None:
        first_id = 0 if (directory / "0.txt").is_file() else 1
        if first_id == 0 and (directory / f"{len(labels)}.txt").is_file():
            raise ValueError("Both numberings are present. Set --first-id to 0 or 1.")

    graphs, features = [], []
    for graph_id in range(first_id, first_id + len(labels)):
        edge_path = directory / f"{graph_id}.txt"
        graph = from_edgelist(edge_path)
        matrix = _load_features(directory / f"{graph_id}_feat.npy")
        if any(not 0 <= node < len(matrix) for node in graph.nodes):
            raise ValueError(f"{edge_path} has node IDs outside the feature matrix")
        for node in range(len(matrix)):
            graph.add_node(node)
        graphs.append(graph)
        features.append(matrix)
    return GraphDataset(graphs, labels, features, _feature_time_resolution(directory))
