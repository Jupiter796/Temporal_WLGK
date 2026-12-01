"""Reusable building blocks for synthetic temporal-graph experiments."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


ProbabilityFunction = Callable[[int], float]
TimeFilter = Callable[[int], bool]
DelayFunction = Callable[[int, random.Random], int]


def generate_uniform_temporal_graph(
    num_nodes: int, num_edges: int,  rng: random.Random, max_time: int = 100,
) -> nx.Graph:
    """Generate a static G(n, m) topology with uniformly sampled edge times."""
    graph = nx.gnm_random_graph(num_nodes, num_edges, seed=rng)
    for source, target in graph.edges:
        graph.edges[source, target]["time"] = rng.randint(0, max_time)
    return graph


def generate_variable_size_temporal_graph(
    max_time: int, rng: random.Random, node_offset: int = 10
) -> nx.Graph:
    """Generate a temporal graph with random size and average degree."""
    num_nodes = rng.randint(70 + node_offset, 130 + node_offset)
    num_edges = int(num_nodes * rng.uniform(5, 15))
    return generate_uniform_temporal_graph(num_nodes, num_edges, max_time, rng)


def generate_interarrival_temporal_graph(
    num_nodes: int,
    num_edges: int,
    interarrival: Callable[[np.random.Generator], float],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> nx.Graph:
    """Generate a graph whose chronologically ordered edges have sampled gaps."""
    graph = nx.gnm_random_graph(num_nodes, num_edges, seed=rng)
    edges = list(graph.edges)
    rng.shuffle(edges)
    current_time = 0
    for source, target in edges:
        current_time += max(1, int(interarrival(np_rng)))
        graph.edges[source, target]["time"] = current_time
    return graph


def transform_edge_times(
    graph: nx.Graph, factor: float | tuple[float, float], rng: random.Random
) -> nx.Graph:
    """Return a copy whose timestamps are multiplied by a fixed or random factor."""
    transformed = graph.copy()
    for source, target, attributes in transformed.edges(data=True):
        multiplier = rng.uniform(*factor) if isinstance(factor, tuple) else factor
        attributes["time"] = int(attributes["time"] * multiplier)
    return transformed


def run_si(
    graph: nx.Graph,
    seed_count: int,
    target_ratio: float,
    probability: float | ProbabilityFunction,
    rng: random.Random,
    *,
    time_filter: TimeFilter | None = None,
    infection_delay: DelayFunction | None = None,
) -> tuple[nx.Graph, int | None]:
    """Run synchronous SI diffusion and return the labeled graph and stop time.

    Nodes infected at a timestamp become eligible to transmit only at a later
    timestamp.  ``probability`` may be a constant or a function of time.
    """
    if not graph.nodes:
        return graph.copy(), None
    if not 0 < seed_count <= len(graph):
        raise ValueError("seed_count must be between 1 and the number of nodes.")
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1].")

    result = graph.copy()
    for node in result.nodes:
        result.nodes[node]["infected"] = False
        result.nodes[node]["infection_time"] = None

    seeds = rng.sample(list(result.nodes), seed_count)
    for node in seeds:
        result.nodes[node]["infected"] = True
        result.nodes[node]["infection_time"] = 0
    infected = set(seeds)
    target_count = max(seed_count, int(np.ceil(len(result) * target_ratio)))

    edges_by_time: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for source, target, attributes in result.edges(data=True):
        edges_by_time[int(attributes["time"])].append((source, target))

    last_time: int | None = None
    for timestamp in sorted(edges_by_time):
        if len(infected) >= target_count:
            return result, timestamp
        if time_filter is not None and not time_filter(timestamp):
            continue
        new_infections: dict[int, int] = {}
        p = probability(timestamp) if callable(probability) else probability
        if not 0 <= p <= 1:
            raise ValueError(f"Transmission probability must be in [0, 1], got {p}.")
        for source, target in edges_by_time[timestamp]:
            for infected_node, susceptible_node in ((source, target), (target, source)):
                if infected_node in infected and susceptible_node not in infected and rng.random() < p:
                    infection_time = timestamp if infection_delay is None else infection_delay(timestamp, rng)
                    new_infections[susceptible_node] = infection_time
        for node, infection_time in new_infections.items():
            result.nodes[node]["infected"] = True
            result.nodes[node]["infection_time"] = infection_time
        infected.update(new_infections)
        last_time = timestamp
    return result, last_time


def export_generated_dataset(
    graphs: Sequence[nx.Graph], labels: Sequence[int], output_dir: str | Path, max_time: int,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Export numbered edge lists, infection feature arrays, labels and metadata."""
    if len(graphs) != len(labels):
        raise ValueError("graphs and labels must have equal length.")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for graph_id, graph in enumerate(graphs, start=1):
        expected_nodes = set(range(len(graph)))
        if set(graph.nodes) != expected_nodes:
            raise ValueError(f"Graph {graph_id} needs node IDs 0..{len(graph) - 1} for feature export.")
        edge_rows = sorted(
            ((source, target, data["time"]) for source, target, data in graph.edges(data=True)),
            key=lambda row: (row[2], row[0], row[1]),
        )
        with (directory / f"{graph_id}.txt").open("w", encoding="utf-8") as file:
            for source, target, timestamp in edge_rows:
                file.write(f"{source},{target},{timestamp}\n")

        features = np.zeros((len(graph), max_time + 1), dtype=np.float32)
        for node, attributes in graph.nodes(data=True):
            infection_time = attributes.get("infection_time")
            if attributes.get("infected") and infection_time is not None:
                if isinstance(infection_time, tuple):
                    infection_time = infection_time[-1]
                features[node, max(0, min(int(infection_time), max_time)):] = 1.0
        np.save(directory / f"{graph_id}_feat.npy", features)
    np.save(directory / "labels.npy", np.asarray(labels, dtype=np.int64))
    with (directory / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata or {}, file, ensure_ascii=False, indent=2)


def generate_class(
    count: int, graph_factory: Callable[[], nx.Graph], diffusion: Callable[[nx.Graph], tuple[nx.Graph, int | None]]
) -> tuple[list[nx.Graph], list[int | None]]:
    """Generate a class of temporal graphs and collect their diffusion stop times."""
    graphs, stop_times = [], []
    for _ in range(count):
        graph, stop_time = diffusion(graph_factory())
        graphs.append(graph)
        stop_times.append(stop_time)
    return graphs, stop_times
