"""Generate the Periodic Diffusion (PD) dataset."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from simulation import export_generated_dataset, generate_uniform_temporal_graph, run_si


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().with_name("PD"))
    parser.add_argument("--graphs-per-class", type=int, default=190)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    max_time = 200
    fast_probability = lambda timestamp: 0.4 * math.sin(math.pi * timestamp / 10) + 0.5
    graphs, labels, stop_times = [], [], []
    for label, probability in enumerate((fast_probability, 0.5)):
        for _ in range(args.graphs_per_class):
            graph = generate_uniform_temporal_graph(100, 900, rng, max_time)
            result, stop_time = run_si(graph, 1, 0.5, probability, rng)
            graphs.append(result)
            labels.append(label)
            stop_times.append(stop_time)
    export_generated_dataset(graphs, labels, args.output_dir, max_time,
                             {"experiment": "time_dependent_probability", "seed": args.seed, "stop_times": stop_times})


if __name__ == "__main__":
    main()
