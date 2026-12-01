"""Generate the Diffusion Intensity (DI) dataset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from simulation import export_generated_dataset, generate_uniform_temporal_graph, run_si


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().with_name("DI"))
    parser.add_argument("--graphs-per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    max_time, probabilities = 200, (0.2, 0.5, 0.8)
    graphs, labels = [], []
    for label, probability in enumerate(probabilities):
        for _ in range(args.graphs_per_class):
            graph = generate_uniform_temporal_graph(100, 900, rng, max_time)
            graphs.append(run_si(graph, 1, 0.5, probability, rng)[0])
            labels.append(label)
    export_generated_dataset(graphs, labels, args.output_dir, max_time,
                             {"experiment": "three_diffusion_rates", "probabilities": probabilities, "seed": args.seed})


if __name__ == "__main__":
    main()
