from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import ot
import pandas as pd
import torch
import torch.nn.functional as F

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENT_DIR.parent
CATEGORIES = ("active_snapshot", "activity_driven", "random", "sequence", "time")
PERTURBATION = "0.4"


@torch.no_grad()
def get_embeddings_time_aggregate(data, node_num=200, node_dim=2, time_dim=6, device="cpu", idx=0):
    """Aggregate neighbor features synchronously at each timestamp and process timestamps in order of first appearance."""
    edges_by_time = defaultdict(list)
    for edge in data:
        source, target, timestamp = (int(value) for value in edge[:3])
        edges_by_time[timestamp].append((source, target))
        edges_by_time[timestamp].append((target, source))

    embeddings = torch.zeros((node_num, node_dim + time_dim), device=device)
    node_features = embeddings[:, :node_dim]
    time_features = embeddings[:, node_dim:]
    node_features[:, 0] = 0.03
    node_features[:, 1] = 0.02

    # Compute the fixed cosine time encodings used by TimeEncode in a batch.
    timestamps = torch.tensor(list(edges_by_time), dtype=torch.float32, device=device)
    frequencies = torch.as_tensor(
        1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32), device=device
    )
    encoded_times = F.normalize(torch.cos(timestamps[:, None] * frequencies), dim=1)

    neighbor_sums = torch.zeros_like(node_features)
    for edges, encoded_time in zip(edges_by_time.values(), encoded_times):
        receivers, neighbors = torch.tensor(edges, dtype=torch.long, device=device).unbind(dim=1)
        normalized = F.normalize(embeddings[neighbors], dim=1)[:, :node_dim]
        neighbor_sums.zero_()
        neighbor_sums.index_add_(0, receivers, normalized)
        degrees = receivers.bincount(minlength=node_num).unsqueeze(1)

        # Read the embeddings before the updates at this timestamp, then accumulate the results together.
        node_features.add_(neighbor_sums / degrees.clamp_min(1))
        time_features.add_((degrees > 0) * encoded_time)

    return embeddings.cpu().numpy()


def compute_pairwise_wasserstein_emb(
        labels_1, labels_2, h, sinkhorn=False, discrete=False, sinkhorn_lambda=1e-2
):
    """Compute the Wasserstein distance between two sets of node embeddings."""
    metric = "hamming" if discrete else "euclidean"
    costs = ot.dist(labels_1, labels_2, metric=metric)
    if not sinkhorn:
        return ot.emd2([], [], costs)

    weights_1 = np.full(len(labels_1), 1 / len(labels_1))
    weights_2 = np.full(len(labels_2), 1 / len(labels_2))
    transport = ot.sinkhorn(weights_1, weights_2, costs, sinkhorn_lambda, numItermax=50)
    return np.sum(transport * costs)


def _embed_csv(path):
    edges = pd.read_csv(path, usecols=[0, 1, 2]).astype(np.int64).to_numpy(copy=True)
    if len(edges) == 0:
        raise ValueError(f"No temporal edges found in {path}")

    # Remap nonconsecutive node IDs to row indices in the embedding matrix.
    nodes, indices = np.unique(edges[:, :2].ravel(), return_inverse=True)
    edges[:, :2] = indices.reshape(-1, 2)
    return get_embeddings_time_aggregate(edges, node_num=len(nodes))


def compute_distance_matrix(embeddings):
    """Compute distances in the strict upper triangle and mirror them into the lower triangle."""
    count = len(embeddings)
    distances = np.zeros((count, count))
    for i, left in enumerate(embeddings):
        for j in range(i + 1, count):
            value = compute_pairwise_wasserstein_emb(left, embeddings[j], 1)
            distances[i, j] = distances[j, i] = value
        if (i + 1) % 50 == 0 or i + 1 == count:
            print(f"Distance matrix progress {i + 1}/{count}", flush=True)
    return distances


def run_experiment(
        dataset_name="InVS",
        samples_per_category=100,
        *,
        graph_dir=EXPERIMENT_DIR / "datasets",
        embedding_dir=EXPERIMENT_DIR / "data_syn" / "graph_emb",
        result_dir=EXPERIMENT_DIR / "kernel_matrix",
):
    graph_dir = Path(graph_dir)
    embedding_dir = Path(embedding_dir)
    result_dir = Path(result_dir)
    graph_paths = [
        graph_dir / f"{dataset_name}-{category}" / f"EL{i}_{PERTURBATION}.csv"
        for category in CATEGORIES
        for i in range(1, samples_per_category + 1)
    ]
    for path in graph_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input graph file not found at {path}")

    embedding_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    embeddings = []
    for i, path in enumerate(graph_paths, start=1):
        embedding = _embed_csv(path)
        np.save(embedding_dir / f"{path.parent.name}_{path.stem}.npy", embedding)
        embeddings.append(embedding)
        if i % 10 == 0 or i == len(graph_paths):
            print(f"Node embedding progress {i}/{len(graph_paths)}", flush=True)

    embedded = perf_counter()
    distances = compute_distance_matrix(embeddings)
    computed = perf_counter()
    K = np.exp(-0.01 * distances)
    np.save(result_dir / f"K_{PERTURBATION}_{dataset_name}.npy", K)

    print(f"Dataset {dataset_name}")
    print(f"Embedding time {embedded - started:.2f} s")
    print(f"Distance matrix computation time {computed - embedded:.2f} s")
    print(f"Total elapsed time {perf_counter() - started:.2f} s")
    return distances


if __name__ == "__main__":
    run_experiment(dataset_name="ia", samples_per_category=100)
