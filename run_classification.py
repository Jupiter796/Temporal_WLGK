"""Compute a temporal graph kernel and evaluate classification with cross-validation."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from common.evaluation import coerce_labels, cross_val_scores, stratified_folds
from dataloader import GraphDataset, load_generated_data, load_tu_dataset
from swl.kernel import SWLConfig, ta_swl_kernel_matrix
from tdwl import TDWLConfig, tdwl_kernel_matrix
from twl import TWLConfig, twl_kernel_matrix


ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "swl": SWLConfig(),
    "twl": TWLConfig(),
    "tdwl": TDWLConfig(iterations=3, gamma=0.5, sinkhorn=False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=DEFAULTS)
    parser.add_argument("source", choices=("tu", "generated"))
    parser.add_argument("data_dir", type=Path, help="Directory containing the dataset files.")
    parser.add_argument("--features", type=Path, help="Per-graph continuous feature matrices for TU TDWL.")
    parser.add_argument("--first-id", type=int, choices=(0, 1), help="First file ID for generated data.")
    parser.add_argument("--config", type=Path, help="JSON object of fixed kernel parameters.")
    parser.add_argument("--output-dir", type=Path, help="Default: results/<dataset>/<method>/ beside this script.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--C", dest="c", type=float, default=5.0, help="SVM regularization.")
    parser.add_argument("--limit-per-class", type=int, help="Use the first N samples in each class.")
    args = parser.parse_args()
    if not math.isfinite(args.c) or args.c <= 0:
        parser.error("--C must be finite and positive")
    if args.limit_per_class is not None and args.limit_per_class < 1:
        parser.error("--limit-per-class must be positive")
    if args.features is not None and (args.source, args.method) != ("tu", "tdwl"):
        parser.error("--features is for continuous TU attributes with TDWL")
    if args.first_id is not None and args.source != "generated":
        parser.error("--first-id is for generated datasets")
    return args


def load_config(method: str, path: Path | None) -> SWLConfig | TWLConfig | TDWLConfig:
    config = DEFAULTS[method]
    if path is not None:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("--config must contain a JSON object")
        if isinstance(config, (SWLConfig, TWLConfig)):
            # Accept legacy settings saved before these fields were removed.
            values.pop("feature_bins", None)
            if values.pop("target_window", None) is not None:
                raise ValueError("Use a fixed num_windows for classification")
        if isinstance(config, TWLConfig):
            bin_scale = values.pop("bin_scale", 1.0)
            if bin_scale != 1.0:
                if not math.isfinite(bin_scale) or bin_scale <= 0:
                    raise ValueError("bin_scale must be finite and positive")
                bin_size = values.get("bin_size")
                if bin_size is None:
                    raise ValueError("bin_scale requires an explicit bin_size")
                values["bin_size"] = bin_size * bin_scale
        # Accept older TDWL config files that explicitly set the former default.
        if isinstance(config, TDWLConfig) and values.get("psd_policy") == "none":
            del values["psd_policy"]
        config = replace(config, **values)
    # The full Gram matrix can be shared across folds with fixed kernel parameters.
    if isinstance(config, SWLConfig) and config.sigma is None:
        raise ValueError("Use a fixed, positive sigma for SWL classification")
    return config


def compute_kernel(
    dataset: GraphDataset, indices: np.ndarray, config: SWLConfig | TWLConfig | TDWLConfig,
) -> np.ndarray:
    graphs = [dataset.graphs[i] for i in indices]
    features = None if dataset.features is None else [dataset.features[i] for i in indices]
    if isinstance(config, TDWLConfig):
        return tdwl_kernel_matrix(graphs, config, feature_matrices=features)[0]

    if features is not None:
        # Window labels index absolute integer times. Keep the column for each time unit.
        features = [matrix[:, ::dataset.feature_time_resolution] for matrix in features]
    if isinstance(config, SWLConfig):
        return ta_swl_kernel_matrix(graphs, config, node_features=features)
    return twl_kernel_matrix(graphs, config, node_features=features)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    config = load_config(args.method, args.config)
    if args.source == "tu":
        dataset = load_tu_dataset(data_dir, args.features)
    else:
        dataset = load_generated_data(data_dir, args.first_id)

    labels = coerce_labels(dataset.labels)
    indices = np.arange(len(labels))
    if args.limit_per_class is not None:
        indices = np.sort(np.concatenate([
            np.flatnonzero(labels == label)[:args.limit_per_class] for label in np.unique(labels)
        ]))
        labels = labels[indices]
    folds = stratified_folds(labels, args.folds, args.seed)
    print(f"{args.method.upper()} on {data_dir.name} ({len(labels)} graphs)", flush=True)
    kernel = compute_kernel(dataset, indices, config)

    krein = args.method in {"swl", "tdwl"}
    scores = cross_val_scores(kernel, labels, folds, c=args.c, krein=krein)
    metrics = {
        "dataset": data_dir.name,
        "source": args.source,
        "method": args.method,
        "config": asdict(config),
        "classifier": "KSVM" if krein else "SVM",
        "folds": args.folds,
        "seed": args.seed,
        "C": args.c,
        "n_graphs": len(labels),
        "sample_indices": indices.tolist(),
        "test_indices": [test.tolist() for _, test in folds],
        "fold_accuracy": scores,
        "accuracy_mean": float(np.mean(scores)),
    }

    output = args.output_dir or ROOT / "results" / data_dir.name / args.method
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "kernel.npy", kernel)
    np.save(output / "labels.npy", labels)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Accuracy: {metrics['accuracy_mean']:.2%}")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
