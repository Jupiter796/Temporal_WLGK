"""Generate the single-root Temporal Melody (TM) dataset.

Each sample is copied from one root graph. A random subset of edge timestamps is
permuted within that subset, preserving the graph topology and timestamp multiset.
"""

import argparse
import csv
import os
import random
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from util import graph2TUdata

OUTPUT_DIR = Path(__file__).resolve().with_name("TM_dataset")


def generate_root_graph(num_nodes=50, num_edges=500, min_time=0, max_time=100, seed=42):
    """Create one G(n,m) root graph with an integer timestamp on each edge."""
    if num_edges > num_nodes * (num_nodes - 1) // 2:
        raise ValueError("Too many edges for a simple undirected graph.")
    if min_time > max_time:
        raise ValueError("min_time must be <= max_time.")

    G = nx.gnm_random_graph(num_nodes, num_edges, seed=seed)
    timestamp_rng = random.Random(seed)
    for u, v in G.edges():
        G[u][v]["time"] = timestamp_rng.randint(min_time, max_time)
    return G


def perturb_timestamps(root_graph, fraction, seed):
    """Shuffle timestamps on a uniformly sampled subset of root edges.

    The shuffle is restricted to selected edges, so every output retains the
    root graph's exact timestamp multiset. Each call starts from the root graph.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1.")

    H = root_graph.copy()
    edges = sorted((min(u, v), max(u, v)) for u, v in root_graph.edges())
    count = int(round(len(edges) * fraction))
    if count < 2:
        raise ValueError("At least two edges must be selected to shuffle timestamps.")

    rng = random.Random(seed)
    for _ in range(1000):
        selected = rng.sample(edges, count)
        selected_times = [float(root_graph[u][v]["time"]) for u, v in selected]
        if len(set(selected_times)) >= 2:
            break
    else:
        raise ValueError("Could not sample edges with distinct timestamps to shuffle.")

    shuffled_times = selected_times.copy()
    rng.shuffle(shuffled_times)
    while shuffled_times == selected_times:
        rng.shuffle(shuffled_times)

    for (u, v), timestamp in zip(selected, shuffled_times):
        H[u][v]["time"] = timestamp

    changed_edges = sum(a != b for a, b in zip(selected_times, shuffled_times))
    return H, count, changed_edges


def temporal_si_simulation(G, seed_nodes, p=0.5, target_fraction=0.5, random_seed=None):
    """Run synchronous SI transmission over timestamp-sorted edges."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1.")
    if not 0.0 <= target_fraction <= 1.0:
        raise ValueError("target_fraction must be between 0 and 1.")

    H = G.copy()
    nodes = list(H.nodes())
    rng = random.Random(random_seed)
    for node in nodes:
        H.nodes[node]["infected"] = False
        H.nodes[node]["infection_time"] = np.inf

    for node in seed_nodes:
        if node not in H:
            raise ValueError(f"Seed node {node} is not in the graph.")
        H.nodes[node]["infected"] = True
        H.nodes[node]["infection_time"] = 0.0

    if not nodes:
        return H

    target = max(1, int(len(nodes) * target_fraction))
    time_groups = {}
    for u, v, data in H.edges(data=True):
        time_groups.setdefault(float(data["time"]), []).append((u, v))

    for timestamp in sorted(time_groups):
        newly_infected = set()
        for u, v in time_groups[timestamp]:
            u_active = (H.nodes[u]["infected"] and
                        H.nodes[u]["infection_time"] <= timestamp)
            v_active = (H.nodes[v]["infected"] and
                        H.nodes[v]["infection_time"] <= timestamp)
            if u_active and not v_active and rng.random() < p:
                newly_infected.add(v)
            elif v_active and not u_active and rng.random() < p:
                newly_infected.add(u)

        for node in newly_infected:
            if not H.nodes[node]["infected"]:
                H.nodes[node]["infected"] = True
                H.nodes[node]["infection_time"] = float(timestamp)

        if sum(bool(H.nodes[node]["infected"]) for node in nodes) >= target:
            break

    return H


def save_graph(G, graph_id, output_dir, max_time=100):
    """Write the edge list and the node infection states at integer times."""
    os.makedirs(output_dir, exist_ok=True)
    nodes = sorted(G.nodes())
    if nodes != list(range(len(nodes))):
        raise ValueError("Node IDs must be consecutive integers starting at 0.")

    graph_stem = f"{graph_id+1}" if isinstance(graph_id, int) else f"graph_{graph_id}"
    edge_path = os.path.join(output_dir, f"{graph_stem}.txt")
    edges = sorted(
        G.edges(data=True),
        key=lambda e: (float(e[2]["time"]), min(e[0], e[1]), max(e[0], e[1])),
    )
    with open(edge_path, "w", encoding="utf-8", newline="") as f:
        for u, v, data in edges:
            f.write(f"{u},{v},{int(data['time'])}\n")

    num_steps = int(max_time) + 1
    features = np.zeros((len(nodes), num_steps), dtype=np.float32)
    for node in nodes:
        if G.nodes[node].get("infected", False):
            infection_time = G.nodes[node].get("infection_time", np.inf)
            if np.isfinite(infection_time):
                start = round(float(infection_time))
                start = max(0, min(start, num_steps - 1))
                features[node, start:] = 1.0

    np.save(os.path.join(output_dir, f"{graph_stem}_feat.npy"), features)


def build_dataset(num_samples_per_class=190, num_nodes=50, num_edges=500, seed=42):
    """Build a balanced dataset from one shared root graph."""
    master_rng = random.Random(seed)
    root_seed = master_rng.randrange(0, 2**31)
    root = generate_root_graph(num_nodes, num_edges, seed=root_seed)

    seed_rng = random.Random(root_seed + 1)
    # Match the TR generator by starting with one infected node.
    seed_count = min(1, num_nodes)
    initial_nodes = seed_rng.sample(sorted(root.nodes()), seed_count)

    dataset = []
    records = []
    for repetition in range(num_samples_per_class):
        # Match diffusion RNG seeds across class labels for each repetition.
        diffusion_seed = master_rng.randrange(0, 2**31)
        for label, fraction in (
            (0, 0.15),
            (1, 0.6),
        ):
            perturb_seed = master_rng.randrange(0, 2**31)
            sample, selected_count, changed_count = perturb_timestamps(
                root, fraction, perturb_seed
            )
            sample = temporal_si_simulation(
                sample,
                seed_nodes=initial_nodes,
                p=0.5,
                target_fraction=0.5,
                random_seed=diffusion_seed,
            )
            dataset.append((sample, label))
            records.append({
                "graph_id": len(dataset) - 1,
                "label": label,
                "repetition": repetition,
                "root_graph_id": 0,
                "perturb_fraction": fraction,
                "selected_edges": selected_count,
                "changed_edges": changed_count,
                "diffusion_seed": diffusion_seed,
                "perturb_seed": perturb_seed,
            })

    return root, root_seed, initial_nodes, dataset, records


def validate_dataset(root, dataset, records, samples_per_class=190):
    """Check counts, shared topology, and timestamp multiset preservation."""
    if len(dataset) != 2 * samples_per_class:
        raise ValueError(f"Expected {2 * samples_per_class} samples, got {len(dataset)}.")

    root_edges = {frozenset((u, v)) for u, v in root.edges()}
    root_times = Counter(int(data["time"]) for _, _, data in root.edges(data=True))
    class_counts = Counter(label for _, label in dataset)
    if class_counts != {0: samples_per_class, 1: samples_per_class}:
        raise ValueError(f"Unexpected class counts: {class_counts}.")

    for G, _label in dataset:
        edge_set = {frozenset((u, v)) for u, v in G.edges()}
        if edge_set != root_edges:
            raise ValueError("A sample does not share the root topology.")
        sample_times = Counter(int(data["time"]) for _, _, data in G.edges(data=True))
        if sample_times != root_times:
            raise ValueError("A sample changed the root timestamp multiset.")

    if any(record["changed_edges"] == 0 for record in records):
        raise ValueError("A sample did not change any selected edge timestamp.")


def export_tu_dataset(dataset, output_dir=OUTPUT_DIR):
    """Export graph samples using the graph2TUdata interface"""
    os.makedirs(output_dir, exist_ok=True)
    graphs = [graph for graph, _label in dataset]
    labels = [label for _graph, label in dataset]
    graph2TUdata(graphs, labels=labels, path_dir=output_dir)
    print(f"TU-format export completed: {os.path.abspath(output_dir)}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--graphs-per-class", type=int, default=190)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.graphs_per_class < 1:
        parser.error("--graphs-per-class must be positive")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    root, root_seed, initial_nodes, dataset, records = build_dataset(
        num_samples_per_class=args.graphs_per_class, seed=args.seed,
    )
    validate_dataset(root, dataset, records, args.graphs_per_class)

    save_graph(root, "root", output_dir, max_time=100)
    labels = []
    for graph_id, (G, label) in enumerate(dataset):
        save_graph(G, graph_id, output_dir)
        labels.append(label)

    np.save(os.path.join(output_dir, "labels.npy"),
            np.asarray(labels, dtype=np.int64))
    with open(os.path.join(output_dir, "sample_metadata.csv"), "w",
              encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    export_tu_dataset(dataset, output_dir=output_dir)

    with open(os.path.join(output_dir, "metadata.txt"), "w", encoding="utf-8") as f:
        f.write("Dataset: Temporal Melody (TM)\n")
        f.write("Version: 2\n")
        f.write("root_graph_count: 1\n")
        f.write(f"num_samples: {len(dataset)}\n")
        f.write(f"samples_per_class: {args.graphs_per_class}\n")
        f.write("num_nodes: 50\n")
        f.write("num_edges: 500\n")
        f.write("timestamp_range: [0, 100]\n")
        f.write("timestamp_multiset: preserved from root graph in every sample\n")
        f.write("SI_p: 0.5\nSI_s_initial_nodes: 1\nSI_I_target_fraction: 0.5\n")
        f.write(f"random_seed: {args.seed}\nroot_seed: {root_seed}\n")
        f.write(f"initial_infected_nodes: {initial_nodes}\n")
        f.write("All samples share one root topology; split evaluation cannot test unseen-topology generalization.\n")

    print("TM dataset generation finished.")
    print(f"Root graph count: 1 (seed={root_seed})")
    print(f"Total samples: {len(dataset)}")
    print(f"Class 0 samples: {sum(label == 0 for _, label in dataset)}")
    print(f"Class 1 samples: {sum(label == 1 for _, label in dataset)}")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
