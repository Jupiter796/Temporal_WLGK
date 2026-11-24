# Efficient Temporal Weisfeiler-Lehman Graph Kernels with Evolutionary Position Preservation

This repository implements SWL, TWL, and TDWL for temporal graph classification. The experiment runner computes a Gram matrix and evaluates graph classification with stratified cross-validation.

## Installation

Use Python 3.10 and run the commands from the repository root. The dependency versions are pinned to the environment used to verify this release. The examples run on CPU.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run each kernel on the same samples and folds.

```bash
python run_classification.py tdwl tu data/dblp_ct1
python run_classification.py tdwl generated data/TR_dataset

python run_classification.py swl generated data/TR_dataset
python run_classification.py twl generated data/TR_dataset
```

## Datasets

### Synthetic data

Call a generator with no arguments to write its default dataset. Each script accepts `--output-dir`, `--graphs-per-class`, and `--seed`.

The `generated` input takes a directory containing `labels.npy`, `<i>.txt`, and `<i>_feat.npy`. Each edge list contains headerless comma-separated `source,target,timestamp` rows.  The sample IDs are consecutive and align with the order of `labels.npy`. The supplied generators number their samples from 1. Use `--first-id 0` for a zero-based corpus.

For SWL and TWL, each feature column gives the categorical node label at an integer timestamp. If `metadata.txt` specifies multiple feature columns per time unit, the runner takes the column at each integer time. TDWL uses the complete feature matrix.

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

For Forum-java, supply a TU-format export and pass the continuous node attributes with `--features`. That directory holds `1_feat.npy`, `2_feat.npy`, and so on in graph-label order. Each matrix uses the graph's local node order and the same feature width across graphs. [Forum-java source data](https://github.com/Jie-0828/TP-GNN/tree/main/Dataset/Forum-java)

```bash
python run_classification.py tdwl tu data/forum_java --features data/forum_java_features
```

## Experiment settings and outputs

TWL uses a precomputed-kernel SVM. SWL and TDWL use Krein SVM with the spectral transformation fitted on each training fold. 

Results are written to `results/<dataset>/<method>/` by default. Use `--output-dir` to save a run elsewhere.

| File | Contents |
| --- | --- |
| `kernel.npy` | Graph-by-graph Gram matrix |
| `labels.npy` | Class labels in Gram matrix row order |
| `metrics.json` | Kernel settings, sample and fold indices, per-fold accuracy, and mean accuracy across folds |
