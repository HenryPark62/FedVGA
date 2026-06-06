# Paper Experiments

This folder contains clean entry points for the conference-paper experiments.
It reuses the validated dataset loaders and training loops in `scripts/`, but
keeps the paper-facing commands, configs, and VWA version definitions in one
place.

## 1. Backbone Selection

```powershell
python paper_experiments/backbone_selection.py --config paper_experiments/configs/backbone_selection.yaml
```

Outputs are written to `paper_results/backbone_selection`.

## 2. Centralized And FL Baselines

```powershell
python paper_experiments/federated_learning.py --config paper_experiments/configs/federated_learning.yaml --algorithms centralized fedavg fedprox fedadam fedyogi
```

Outputs are written to `paper_results/federated_learning/<algorithm>`.
Each algorithm also writes pooled and client-wise test summaries, for example
`fedavg_test_summary.csv` and `fedavg_client_test_summary.csv`.

## 3. Analysis Figures

After federated learning finishes, create pooled-test confusion matrices:

```powershell
python paper_experiments/plot_confusion_matrices.py --config paper_experiments/configs/federated_learning.yaml --methods centralized fedavg fedprox fedadam fedyogi --normalized
```

Create pooled-test t-SNE plots:

```powershell
python paper_experiments/plot_tsne.py --config paper_experiments/configs/federated_learning.yaml --methods centralized fedavg fedprox fedadam fedyogi
```

## 4. VWA Version Experiments

```powershell
python paper_experiments/vwa_versions.py --config paper_experiments/configs/vwa_versions.yaml --versions v1 v2 v3
```

Outputs are written to `paper_results/vwa_versions/vwa_v*`.

Note: VWA is reserved for the extended journal method. Do not include these
results in the conference paper unless the research plan changes.

## VWA Score Definitions

For client `i`, the aggregation weight is proportional to:

```text
client_train_size_i * score_i
```

where:

```text
VWA v1: score_i = QWK_i
VWA v2: score_i = 0.7 * QWK_i + 0.3 * MacroF1_i
VWA v3: score_i = 0.6 * QWK_i + 0.3 * MacroF1_i + 0.1 * Accuracy_i
```

The normalized server aggregation weight is:

```text
alpha_i = (n_i * score_i) / sum_j(n_j * score_j)
```

## Dataset Split Rule

APTOS is handled as a predefined-split dataset:

```text
data/APTOS/train_1.csv + train_images -> train only
data/APTOS/valid.csv   + val_images   -> validation only
data/APTOS/test.csv    + test_images  -> test only
```

The other client datasets are split in memory with the configured stratified
`val_ratio` and `test_ratio`. The source dataset folders are not modified.
This rule is applied only inside `paper_experiments`; the legacy scripts and
legacy configs are left unchanged.
