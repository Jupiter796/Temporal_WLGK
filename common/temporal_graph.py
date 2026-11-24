"""Temporal graphs and edge-list input for the three graph kernels."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

__all__ = [
    "TemporalEdge",
    "TemporalEdges",
    "TemporalGraph",
    "TemporalGraphStream",
    "from_edgelist",
    "temporal_clustering_coefficient",
    "temporal_shortest_path",
]


def _string_keys(attributes: Dict[Any, Any]) -> Dict[str, Any]:
    return {str(key): value for key, value in attributes.items()}


class TemporalEdge:
    """A timestamped edge with the optional cost fields used by the sketches."""

    def __init__(
        self,
        u: int = 0,
        v: int = 0,
        time: int = 0,
        cost: float = 0.0,
        traversal_time: int = 0,
    ) -> None:
        self.u_id = u
        self.v_id = v
        self.t = time
        self.cost = cost
        self.traversal_time = traversal_time

    def __repr__(self) -> str:
        return (
            f"TemporalEdge(u={self.u_id}, v={self.v_id}, t={self.t}, "
            f"cost={self.cost}, traversal_time={self.traversal_time})"
        )


TemporalEdges = List[TemporalEdge]


class TemporalGraphStream:
    """A labelled temporal graph stored as a flat edge list."""

    def __init__(
        self,
        label: int = -1,
        edges: Optional[TemporalEdges] = None,
        static_node_labels: Optional[List[int]] = None,
        timed_node_labels: Optional[List[List[Tuple[int, int]]]] = None,
    ) -> None:
        self.label = label
        self.edges = [] if edges is None else edges
        self.static_node_labels = [] if static_node_labels is None else static_node_labels
        self.timed_node_labels = [] if timed_node_labels is None else timed_node_labels

    # -- time span ---------------------------------------------------------
    def get_max_time(self) -> int:
        """Return the largest timestamp (0 for an empty graph)."""
        if not self.edges:
            return 0
        return max(edge.t for edge in self.edges)

    def get_min_time(self) -> int:
        """Return the smallest timestamp (0 for an empty graph)."""
        if not self.edges:
            return 0
        return min(edge.t for edge in self.edges)

    # -- graph size --------------------------------------------------------
    def get_num_nodes(self) -> int:
        """Return the number of nodes."""
        if self.static_node_labels:
            return len(self.static_node_labels)
        return len(self.timed_node_labels)

    def __len__(self) -> int:
        return self.get_num_nodes()

    # -- labels ------------------------------------------------------------
    def getNodeLabelAtTime(self, node_id: int, time: int) -> int:
        """Return the label of ``node_id`` at ``time`` (last record before it)."""
        records = self.timed_node_labels[node_id]
        result = records[0][1]
        for timestamp, label in records:
            if timestamp > time:
                break
            result = label
        return result

    def timestamp_counter(self) -> Dict[int, int]:
        """Return the number of interactions per timestamp, in time order."""
        return dict(sorted(Counter(edge.t for edge in self.edges).items()))

    def __str__(self) -> str:
        return (
            f"TG with {self.get_num_nodes()} nodes and {len(self.edges)} temporal edges; "
            f"label is {self.label}; TW:[{self.get_min_time()}-{self.get_max_time()}]"
            f"\t {self.timestamp_counter()}"
        )



class TemporalGraph:
    """Temporal graph whose edges are dictionaries ``{u, v, timestamp, attributes}``."""

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self.edges: List[Dict[str, Any]] = []
        self.adjacency: Dict[Any, Dict[Any, List[Dict[str, Any]]]] = defaultdict(dict)
        self.nodes: Dict[Any, Dict[Any, Any]] = {}
        self._max_timestamp: Any = 0
        self._min_timestamp: Any = float("inf")
        self.node_feats: Optional[np.ndarray] = None

    # -- node features ------------------------------------------------------
    def load_node_feats(
        self,
        node_feats_file_path: Optional[str] = None,
        node_feat: Optional[np.ndarray] = None,
    ) -> None:
        """Attach a dense node-feature matrix, either directly or from a file."""
        self.node_feats = node_feat if node_feat is not None else np.load(node_feats_file_path)

    # -- construction ------------------------------------------------------
    def add_node(self, node: Any, attributes: Optional[Dict[Any, Any]] = None) -> None:
        """Add a node, merging attributes when it already exists."""
        if node not in self.nodes:
            self.nodes[node] = attributes or {}
        elif attributes:
            self.nodes[node].update(attributes)

    def add_edge(
        self,
        u: Any,
        v: Any,
        timestamp: Any,
        attributes: Optional[Dict[Any, Any]] = None,
    ) -> None:
        """Add a timestamped edge (undirected graphs also index the reverse)."""
        self.add_node(u)
        self.add_node(v)

        edge = {"u": u, "v": v, "timestamp": timestamp, "attributes": attributes or {}}
        self.edges.append(edge)

        if timestamp > self._max_timestamp:
            self._max_timestamp = timestamp
        if timestamp < self._min_timestamp:
            self._min_timestamp = timestamp

        self.adjacency[u].setdefault(v, []).append(edge)
        if not self.directed and u != v:
            self.adjacency[v].setdefault(u, []).append(edge)

    # -- labels ------------------------------------------------------------
    def reset_node_labels(self) -> None:
        """Reset the first attribute of every node to the initial label 0."""
        for node in self.nodes:
            self.nodes[node][0] = 0

    def get_node_label_ndarray(self) -> np.ndarray:
        """Return the node attributes as an array (one row per node)."""
        return np.array([list(self.nodes[i].values()) for i in range(len(self.nodes))])

    def relabel_nodes(self, inplace: bool = False) -> Tuple["TemporalGraph", Dict[Any, int]]:
        """Renumber the nodes to ``0..n-1`` in order of first appearance."""
        mapping = {node: index for index, node in enumerate(self.nodes.keys())}

        if inplace:
            graph = self
            graph.edges = []
            graph.adjacency = defaultdict(dict)
            graph.nodes = {}
        else:
            graph = TemporalGraph(directed=self.directed)

        for old_node, attributes in self.nodes.items():
            graph.add_node(mapping[old_node], dict(attributes))

        for edge in self.edges:
            graph.add_edge(
                mapping[edge["u"]],
                mapping[edge["v"]],
                edge["timestamp"],
                dict(edge["attributes"]),
            )

        graph._min_timestamp = self._min_timestamp
        graph._max_timestamp = self._max_timestamp
        return graph, mapping

    # -- queries -----------------------------------------------------------
    def get_node_neighbors(
        self,
        node: Any,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
        max_neighs: int = 8,
    ) -> List[Tuple[Any, Any]]:
        """Return ``(neighbour, timestamp)`` pairs inside the time interval."""
        if node not in self.adjacency:
            return []

        neighbors = set()
        count = 0
        for neighbor, edge_list in self.adjacency[node].items():
            if start_time is None and end_time is None:
                neighbors.add((neighbor, edge_list[-1]["timestamp"]))
                continue
            for edge in edge_list:
                timestamp = edge["timestamp"]
                in_range = (start_time is None or timestamp >= start_time) and (
                    end_time is None or timestamp <= end_time
                )
                if in_range and count <= max_neighs:
                    neighbors.add((neighbor, timestamp))
                    count += 1
        return list(neighbors)

    def get_node_random_neighbors(
        self,
        node: Any,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
        max_neighs: int = 8,
    ) -> List[Tuple[Any, Any]]:
        """Return at most ``max_neighs`` sampled neighbours, ordered by time."""
        if node not in self.adjacency:
            return []

        neighbors = set()
        for neighbor, edge_list in self.adjacency[node].items():
            if start_time is None and end_time is None:
                neighbors.add((neighbor, edge_list[-1]["timestamp"]))
                continue
            for edge in edge_list:
                timestamp = edge["timestamp"]
                in_range = (start_time is None or timestamp >= start_time) and (
                    end_time is None or timestamp <= end_time
                )
                if in_range:
                    neighbors.add((neighbor, timestamp))

        sample = random.sample(list(neighbors), min(max_neighs, len(neighbors)))
        return sorted(sample, key=lambda item: (item[1], item[0]))

    def temporal_degree(
        self,
        node: Any,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
    ) -> int:
        """Return the number of neighbours inside the time interval."""
        return len(self.get_node_neighbors(node, start_time, end_time))

    # -- conversion --------------------------------------------------------
    def get_temporal_snapshot(self, time: Any, window: Any = None) -> nx.Graph:
        """Return the static snapshot at ``time`` (or over ``[time-window, time]``)."""
        graph = nx.DiGraph() if self.directed else nx.Graph()
        for node, attributes in dict(sorted(self.nodes.items())).items():
            graph.add_node(node, **_string_keys(attributes))

        for edge in self.edges:
            if window is None:
                if edge["timestamp"] == time:
                    graph.add_edge(edge["u"], edge["v"], **edge["attributes"])
            else:
                if time - window <= edge["timestamp"] <= time:
                    graph.add_edge(edge["u"], edge["v"], **edge["attributes"])
        return graph

    def to_networkx(self) -> nx.Graph:
        """Return the time-aggregated NetworkX graph (timestamps are dropped)."""
        graph = nx.DiGraph() if self.directed else nx.Graph()
        for node, attributes in self.nodes.items():
            graph.add_node(node, **_string_keys(attributes))
        for edge in self.edges:
            graph.add_edge(edge["u"], edge["v"], **edge["attributes"])
        return graph

    def to_grakel_static_graph(self, start_time: Any, end_time: Any):
        """Return the GraKeL static graph induced by the interactions in the interval."""
        from grakel import Graph as GraKelGraph

        edge_set = set()
        for edge in self.edges:
            if start_time <= edge["timestamp"] <= end_time:
                u, v = edge["u"], edge["v"]
                edge_set.add((u, v) if self.directed else tuple(sorted((u, v))))

        adjacency: Dict[Any, List[Any]] = defaultdict(list)
        for u, v in edge_set:
            adjacency[u].append(v)
            if not self.directed:
                adjacency[v].append(u)

        node_labels = {node: 0 for node in self.nodes}
        if self.node_feats is not None:
            node_labels = {node: int(self.node_feats[node][end_time]) for node in self.nodes}

        return GraKelGraph(initialization_object=dict(adjacency), node_labels=node_labels)

    # -- aliases matching TemporalGraphStream ------------------------------
    def get_min_time(self) -> Any:
        return self.get_min_timestamp()

    def get_max_time(self) -> Any:
        return self.get_max_timestamp()

    def get_num_nodes(self) -> int:
        return len(self.nodes)

    def get_min_timestamp(self) -> Any:
        return self._min_timestamp

    def get_max_timestamp(self) -> Any:
        return self._max_timestamp

    def __len__(self) -> int:
        return len(self.nodes)

    def __str__(self) -> str:
        return (
            f"TemporalGraph(nodes={len(self.nodes)}, edges={len(self.edges)}, "
            f"directed={self.directed}, min_timestamp={self.get_min_timestamp()}, "
            f"max_timestamp={self.get_max_timestamp()})"
        )



def from_edgelist(
    filepath: str,
    directed: bool = False,
    timestamp_col: int = 2,
    delimiter: str = ",",
    skip_first_row: bool = False,
    init_node_labels: bool = False,
    relabel: bool = False,
) -> TemporalGraph:
    """Build a :class:`TemporalGraph` from a delimited edge-list file.

    ``relabel=True`` compacts the node ids to ``0..n-1``, which is what the
    snapshot-WL scripts need; the default keeps the ids exactly as they appear in
    the file, which is what the TWL scripts assume.
    """
    graph = TemporalGraph(directed)
    with open(filepath, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        skip = skip_first_row
        for row in reader:
            if skip:
                skip = False
                continue
            if len(row) <= timestamp_col:
                continue

            u = int(row[0])
            v = int(row[1])
            raw_timestamp = row[timestamp_col]
            timestamp = float(raw_timestamp) if "." in raw_timestamp else int(raw_timestamp)

            attributes = {
                f"attr_{index}": row[index] for index in range(timestamp_col + 1, len(row))
            }
            graph.add_edge(u, v, timestamp, attributes)

    if relabel:
        graph, _ = graph.relabel_nodes()
    if init_node_labels:
        graph.reset_node_labels()
    return graph


def temporal_clustering_coefficient(
    graph: TemporalGraph,
    start_time: Any = None,
    end_time: Any = None,
) -> Dict[Any, float]:
    """Return the temporal clustering coefficient of every node."""
    coefficients: Dict[Any, float] = {}
    for node in graph.nodes:
        neighbors = graph.get_node_neighbors(node, start_time, end_time)
        if len(neighbors) < 2:
            coefficients[node] = 0.0
            continue

        triangles = 0
        possible = len(neighbors) * (len(neighbors) - 1) / 2
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                n1, n2 = neighbors[i], neighbors[j]
                for edge in graph.edges:
                    if start_time is not None and edge["timestamp"] < start_time:
                        continue
                    if end_time is not None and edge["timestamp"] > end_time:
                        continue
                    if (edge["u"] == n1 and edge["v"] == n2) or (
                        not graph.directed and edge["u"] == n2 and edge["v"] == n1
                    ):
                        triangles += 1
                        break
        coefficients[node] = triangles / possible if possible > 0 else 0.0
    return coefficients


def temporal_shortest_path(
    graph: TemporalGraph,
    source: Any,
    target: Any,
    start_time: Any = None,
    end_time: Any = None,
) -> List[Any]:
    """Return a time-filtered BFS path from ``source`` to ``target``."""
    filtered = [
        edge
        for edge in graph.edges
        if (start_time is None or edge["timestamp"] >= start_time)
        and (end_time is None or edge["timestamp"] <= end_time)
    ]

    queue = deque([(source, [source])])
    visited = {source}
    while queue:
        node, path = queue.popleft()
        if node == target:
            return path
        for edge in filtered:
            if edge["u"] == node and edge["v"] not in visited:
                visited.add(edge["v"])
                queue.append((edge["v"], path + [edge["v"]]))
            if not graph.directed and edge["v"] == node and edge["u"] not in visited:
                visited.add(edge["u"])
                queue.append((edge["u"], path + [edge["u"]]))
    return []
