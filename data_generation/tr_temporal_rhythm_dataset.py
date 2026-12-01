"""Generate the Temporal Rhythm (TR) dataset."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import networkx as nx

from util import graph2TUdata

OUTPUT_DIR = Path(__file__).resolve().with_name("TR_dataset")


def generate_temporal_graph(num_nodes=50, num_edges=500, max_time=100, seed=None):
    """Generate a simple undirected random graph with edge timestamps."""
    if num_edges > num_nodes * (num_nodes - 1) // 2:
        raise ValueError("Too many edges for a simple undirected graph.")
    rng = random.Random(seed)
    G = nx.gnm_random_graph(num_nodes, num_edges, seed=seed)
    for u, v in G.edges():
        G[u][v]["time"] = float(rng.randint(0, int(max_time)))
    return G


def transform_class1(G, t_max=100.0, new_t_max=125.0):
    """Stretch the first 30% of the timeline and shift the later events."""
    H = G.copy()

    times = [
        float(data["time"])
        for _, _, data in H.edges(data=True)
    ]

    if not times:
        return H

    actual_max = max(times)
    if actual_max <= 0:
        for _, _, data in H.edges(data=True):
            data["time"] = 0.0
        return H

    split_old = 0.30 * actual_max
    split_new = 0.55 * new_t_max
    offset = new_t_max - actual_max

    for _, _, data in H.edges(data=True):
        t = float(data["time"])

        if t <= split_old:
            t_new = t * split_new / split_old if split_old else t
        else:
            t_new = t + offset

        data["time"] = float(t_new)

    return H


def transform_class2(G, t_max=100.0, new_t_max=125.0):
    """Keep the first 70% of the timeline and stretch the later events."""
    H = G.copy()

    times = [
        float(data["time"])
        for _, _, data in H.edges(data=True)
    ]

    if not times:
        return H

    actual_max = max(times)
    if actual_max <= 0:
        for _, _, data in H.edges(data=True):
            data["time"] = 0.0
        return H

    split = 0.70 * actual_max
    old_width = actual_max - split
    new_width = new_t_max - split

    for _, _, data in H.edges(data=True):
        t = float(data["time"])

        if t <= split:
            t_new = t
        else:
            t_new = split + (t - split) * new_width / old_width

        data["time"] = float(t_new)

    return H

def temporal_si_simulation(G, s=1, p=0.5, I=0.5, seed_nodes=None, random_seed=None):
    """
    SI diffusion over timestamp-sorted edges.
    Edges sharing a timestamp are processed synchronously.
    """
    H = G.copy()
    nodes = list(H.nodes())
    rng = random.Random(random_seed)

    for node in nodes:
        H.nodes[node]["infected"] = False
        H.nodes[node]["infection_time"] = np.inf

    if not nodes:
        return H

    if seed_nodes is None:
        seed_nodes = rng.sample(nodes, min(int(s), len(nodes)))
    for node in seed_nodes:
        H.nodes[node]["infected"] = True
        H.nodes[node]["infection_time"] = 0.0

    target = max(1, int(len(nodes) * I))
    groups = {}
    for u, v, data in H.edges(data=True):
        groups.setdefault(float(data["time"]), []).append((u, v))

    for t in sorted(groups):
        newly_infected = set()
        for u, v in groups[t]:
            u_active = H.nodes[u]["infected"] and H.nodes[u]["infection_time"] <= t
            v_active = H.nodes[v]["infected"] and H.nodes[v]["infection_time"] <= t
            if u_active and not v_active:
                if rng.random() < p:
                    newly_infected.add(v)
            elif v_active and not u_active:
                if rng.random() < p:
                    newly_infected.add(u)

        for node in newly_infected:
            if not H.nodes[node]["infected"]:
                H.nodes[node]["infected"] = True
                H.nodes[node]["infection_time"] = float(t)

        if sum(bool(H.nodes[n]["infected"]) for n in nodes) >= target:
            break

    return H


def save_graph(G, graph_id, output_dir, max_time=125.0):
    """Save the numbered edge list and node infection states at integer times."""
    os.makedirs(output_dir, exist_ok=True)
    edge_path = os.path.join(output_dir, f"{graph_id}.txt")
    edges = sorted(
        G.edges(data=True),
        key=lambda e: (float(e[2]["time"]), min(e[0], e[1]), max(e[0], e[1]))
    )
    with open(edge_path, "w", encoding="utf-8") as f:
        for u, v, data in edges:
            f.write(f"{u},{v},{int(float(data['time']))}\n")

    nodes = sorted(G.nodes())
    if nodes != list(range(len(nodes))):
        raise ValueError("Node IDs must be consecutive integers starting at 0.")

    num_steps = int(np.ceil(max_time)) + 1
    features = np.zeros((len(nodes), num_steps), dtype=np.float32)
    for node in nodes:
        if G.nodes[node].get("infected", False):
            ti = G.nodes[node].get("infection_time", np.inf)
            if np.isfinite(ti):
                start = round(float(ti))
                start = max(0, min(start, num_steps - 1))
                features[node, start:] = 1.0

    np.save(os.path.join(output_dir, f"{graph_id}_feat.npy"), features)


def build_dataset(
    num_graphs_per_class=100,
    num_nodes=50,
    num_edges=500,
    original_t_max=100.0,
    new_t_max=125.0,
    p=0.5,
    s=1,
    I=0.5,
    random_seed=42,
):
    """Create paired graphs sharing topology, seed nodes, and RNG seed."""
    master_rng = random.Random(random_seed)
    dataset = []

    for _ in range(num_graphs_per_class):
        graph_seed = master_rng.randint(0, 2**31 - 1)
        diffusion_seed = master_rng.randint(0, 2**31 - 1)
        G_base = generate_temporal_graph(
            num_nodes=num_nodes,
            num_edges=num_edges,
            max_time=original_t_max,
            seed=graph_seed,
        )

        G0 = transform_class1(G_base, original_t_max, new_t_max)
        G1 = transform_class2(G_base, original_t_max, new_t_max)

        seed_rng = random.Random(graph_seed + 1)
        seed_nodes = seed_rng.sample(list(G_base.nodes()), min(int(s), len(G_base.nodes())))

        H0 = temporal_si_simulation(
            G0, s=s, p=p, I=I, seed_nodes=seed_nodes, random_seed=diffusion_seed
        )
        H1 = temporal_si_simulation(
            G1, s=s, p=p, I=I, seed_nodes=seed_nodes, random_seed=diffusion_seed
        )

        dataset.append((H0, 0))
        dataset.append((H1, 1))

    return dataset


def export_tu_dataset(dataset, output_dir=OUTPUT_DIR):
    """Export graph samples in TU format."""
    os.makedirs(output_dir, exist_ok=True)
    graphs = [graph for graph, _label in dataset]
    labels = [label for _graph, label in dataset]
    graph2TUdata(graphs, labels=labels, path_dir=output_dir)
    print(f"TU-format export completed: {os.path.abspath(output_dir)}")


def validate_dataset(dataset, new_t_max=125.0):
    for i in range(0, len(dataset), 2):
        G0, y0 = dataset[i]
        G1, y1 = dataset[i + 1]
        assert y0 == 0 and y1 == 1
        assert set(G0.nodes()) == set(G1.nodes())
        e0 = {frozenset((u, v)) for u, v in G0.edges()}
        e1 = {frozenset((u, v)) for u, v in G1.edges()}
        assert e0 == e1

        for G in (G0, G1):
            ts = [float(d["time"]) for _, _, d in G.edges(data=True)]
            if ts:
                assert np.isclose(max(ts), new_t_max), max(ts)
                assert min(ts) >= 0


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

    dataset = build_dataset(
        num_graphs_per_class=args.graphs_per_class,
        num_nodes=100,
        num_edges=500,
        original_t_max=100.0,
        new_t_max=200.0,
        p=0.5,
        s=1,
        I=0.5,
        random_seed=args.seed,
    )

    validate_dataset(dataset, 200.0)

    labels = []
    for graph_id, (G, label) in enumerate(dataset, start=1):
        save_graph(G, graph_id, output_dir, max_time=200.0)
        labels.append(label)

    np.save(os.path.join(output_dir, "labels.npy"), np.asarray(labels, dtype=np.int64))

    with open(os.path.join(output_dir, "metadata.txt"), "w", encoding="utf-8") as f:
        f.write("Dataset: Temporal Rhythm (TR)\n")
        f.write(f"num_graphs_per_class: {args.graphs_per_class}\n")
        f.write("num_nodes: 100\n")
        f.write("num_edges: 500\n")
        f.write("original_t_max: 100.0\n")
        f.write("new_t_max: 200.0\n")
        f.write("SI_p: 0.5\nSI_s: 1\nSI_I: 0.5\n")
        f.write(f"random_seed: {args.seed}\n")
        f.write("Class 0: stretch the first 30% of the timeline and shift the remaining events\n")
        f.write("Class 1: preserve the first 70% of the timeline and stretch the remaining events\n")

    export_tu_dataset(dataset, output_dir=output_dir)

    print("\nDataset generation finished.")
    print(f"Total graphs: {len(dataset)}")
    print(f"Class 0 graphs: {sum(y == 0 for _, y in dataset)}")
    print(f"Class 1 graphs: {sum(y == 1 for _, y in dataset)}")
    print("Original t_max: 100.0")
    print("Shared transformed t_max: 200.0")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
