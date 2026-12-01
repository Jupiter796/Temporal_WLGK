"""Generate the Bursty Diffusion (BD) dataset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from simulation import export_generated_dataset, generate_uniform_temporal_graph, run_si


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().with_name("BD"))
    parser.add_argument("--graphs-per-class", type=int, default=190)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    settings = ((0.2, None), (0.8, lambda timestamp: timestamp % 4 == 0))
    graphs, labels = [], []
    for label, (probability, time_filter) in enumerate(settings):
        for _ in range(args.graphs_per_class):
            graph = generate_uniform_temporal_graph(100, 900, rng)
            graphs.append(run_si(graph, 3, 0.5, probability, rng, time_filter=time_filter)[0])
            labels.append(label)
    export_generated_dataset(graphs, labels, args.output_dir, 100,
                             {"experiment": "continuous_vs_periodic_diffusion", "seed": args.seed})


if __name__ == "__main__":
    main()
