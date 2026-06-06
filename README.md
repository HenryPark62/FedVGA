# FedVGA: Validation-Guided Aggregation for Federated DR Grading

This repository contains the code for 5-class diabetic retinopathy grading under a federated learning setting. The final experiments use 5-fold validation with three participating clients and one unseen external client.

## Experimental Setting

- Backbone: ConvNeXt-Base
- Participating clients: APTOS 2019, DDR, MESSIDOR-2
- Unseen external client: IDRiD
- Input size: 224 x 224
- Local optimizer: AdamW
- Local learning rate: 1e-4
- Weight decay: 0.01
- Local epochs per round: 1
- Maximum communication rounds: 100
- Early stopping: pooled validation QWK, patience 10
- Seed: 42

## Methods

The 5-fold federated runner supports:

- Centralized
- FedAvg
- FedProx
- FedAdagrad
- FedAdam
- FedYogi
- FedVGA-v1
- FedVGA-v2
- FedVGA-v3

Adaptive FedOpt baselines follow the server-update formulation of Reddi et al. Local client training is kept identical across methods for controlled comparison.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version if needed.

## Data Layout

Place datasets under `data/`:

```text
data/
  APTOS/
  DDR/
  messidor-2/
  IDRiD/
```

The repository does not include medical images, trained checkpoints, or generated experiment outputs.

## Run Final 5-Fold Experiments

Run a single method:

```bash
python scripts/federated_cv.py --config configs/federated_cv.yaml --algorithms fedvga_v3
```

Run multiple methods:

```bash
python scripts/federated_cv.py --config configs/federated_cv.yaml --algorithms fedavg fedprox fedadam fedyogi fedvga_v3
```

Run FedAdagrad:

```bash
python scripts/federated_cv.py --config configs/federated_cv.yaml --algorithms fedadagrad
```

Outputs are written to:

```text
results/federated_cv/<method>/
```

Each method writes fold-level histories, best checkpoints, confusion matrices, all-fold summaries, and a final CV summary CSV.

## Citation

If this repository is used in a publication, please cite the associated paper.

