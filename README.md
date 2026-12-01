# Efficient Temporal Weisfeiler-Lehman Graph Kernels with Evolutionary Position Preservation

This repository implements SWL, TWL, and TDWL for temporal graph classification. The experiment runner computes a Gram matrix and evaluates graph classification with stratified cross-validation.

## Installation

Use Python 3.10 and run the commands from the repository root. The dependency versions are pinned to the environment used to verify this release. The examples run on CPU.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run each kernel.

```bash
python run_classification.py tdwl tu data/dblp_ct1
python run_classification.py tdwl generated data/TR_dataset
python run_classification.py swl generated data/TR_dataset
python run_classification.py twl generated data/TR_dataset
```

Use `--config` to run TDWL with a saved JSON configuration.

```bash
python run_classification.py tdwl tu data_TU/dblp_ct1 --config configs/dblp_ct1_tdwl.json
python run_classification.py twl tu data_TU/dblp_ct1 --config configs/dblp_ct1_twl.json
```

Generate a synthetic Temporal Rhythm (TR) dataset and classify it with TDWL.

```bash
python data_generation/tr_temporal_rhythm_dataset.py --output-dir data/TR_dataset
python run_classification.py tdwl generated data/TR_dataset
```

## Project structure

```text
.
├── common/                  # Shared graph, optimal transport, and evaluation utilities
├── swl/                     # Stage-wise Weisfeiler-Lehman kernel
├── twl/                     # Temporal Weisfeiler-Lehman kernel
├── tdwl/                    # Temporal Distributional Weisfeiler-Lehman kernel
├── configs/                 # JSON configurations for classification experiments
├── data_generation/         # Synthetic temporal graph dataset generators
├── data_TU/                 # Real-world temporal graph datasets in TU format
├── results/                 # Classification outputs grouped by dataset and method
├── clustering_exp/          # Graph clustering scripts and notebooks
├── run_classification.py    # Computes kernel matrices and evaluates classification
├── dataloader.py            # Loads TU-format and generated datasets
├── requirements.txt         # Pinned Python dependencies
```

## Datasets

### Synthetic data

The `generated` input takes a directory containing `labels.npy`, `<i>.txt`, and `<i>_feat.npy`. Each edge list contains headerless comma-separated `source,target,timestamp` rows.  The sample IDs are consecutive and align with the order of `labels.npy`.

### Real-world data

Download  and extract each dataset under `data/`. The directory name must match the prefix of its TU files. [downloads](https://chrsmrrs.github.io/datasets/docs/datasets/)

```text
data/dblp_ct1/
  dblp_ct1_A.txt
  dblp_ct1_graph_indicator.txt
  dblp_ct1_graph_labels.txt
  dblp_ct1_edge_attributes.txt
  dblp_ct1_node_labels.txt
```

The loader accepts either `_edge_attributes.txt` or `_edge_labels.txt` for edge timestamps, one per adjacency row. Timed node labels are optional and use alternating timestamp and label values for each node.

```bash
python run_classification.py tdwl tu data/dblp_ct1
```

## Experiment settings and outputs

Results are written to `results/<dataset>/<method>/` by default. Use `--output-dir` to save a run elsewhere.

| File | Contents                              |
| --- |---------------------------------------|
| `kernel.npy` | Graph-by-graph Gram matrix            |
| `labels.npy` | Class labels in Gram matrix row order |
| `metrics.json` | Detailed results                      |
