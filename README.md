# HFEModel: Hamiltonian Feature Evolution for WSI Classification

## Overview

This repository provides the official implementation of the **Hamiltonian Feature Evolution Model (HFEModel)** for Whole Slide Image (WSI) classification in colorectal cancer (CRC) pathology. 

## Project Structure

```
.
├── CRC_NVI.py                 # Main entry point (training and evaluation)
├── engine.py                  # Training/evaluation engine, plotting utilities
├── architecture/
│   └── HFEModel.py            # Model architecture (HFEModel, HamiltonianNetwork, Attn_Net_Gated)
├── datasets/
│   ├── __init__.py
│   └── dataset.py             # HDF5 dataset loading and data splitting
├── utils/
│   └── utils.py               # Utility functions (seed, save, metrics, lr scheduler)
├── config/
│   └── CRC_TASK1.yml          # Default configuration file
├── requirements.txt           # Python dependencies
└── README.md
```

## Requirements

- Python 3.8+
- CUDA-compatible GPU

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

All hyperparameters are configured via YAML files in `config/`. Key parameters in `config/CRC_TASK1.yml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `arch` | Model architecture | `HFEModel` |
| `train_epoch` | Number of training epochs | `50` |
| `lr` | Learning rate | `0.0001` |
| `wd` | Weight decay | `0.00001` |
| `B` | Batch size | `1` |
| `n_class` | Number of classes | `2` |
| `w_loss` | Loss weight (bag vs instance loss) | `0.5` |
| `D_feat` | Input feature dimension | `512` |
| `D_inner` | Inner feature dimension | `448` |
| `use_hamiltonian` | Enable Hamiltonian evolution | `true` |
| `hamiltonian_alpha_init` | Initial value of the learnable evolution intensity | Required in YAML |
| `hamiltonian_time_steps` | Number of evolution steps | `9` |
| `hamiltonian_delta_t` | Evolution step size | `0.01` |
| `hamiltonian_evolution_type` | Evolution type | `symplectic` |
| `use_youden` | Use Youden index for threshold | `1` |
| `early_stopping` | Enable early stopping | `1` |
| `patience` | Early stopping patience | `20` |
| `monitor` | Metric to monitor | `val_auc` |
| `enable_attention_export` | Export attention scores | `1` |
| `wandb_mode` | Wandb mode (online/offline/disabled) | `disabled` |


## Usage

### Training

```bash
python CRC_NVI.py --config config/CRC_TASK1.yml --mode train
```

Override config parameters via command line:

```bash
python CRC_NVI.py --config config/CRC_TASK1.yml --mode train --lr 0.0005 --train_epoch 100
```

### Evaluation

```bash
python CRC_NVI.py --config config/CRC_TASK1.yml --mode evaluate --checkpoint_path /path/to/checkpoint-best.pth
```

## Output

Training outputs are saved under `Output/<timestamp>/`:

```
Output/<timestamp>/
├── images/          # ROC curves, PRC curves, confusion matrices (PNG + PDF)
├── tables/          # Prediction CSVs, threshold info, attention scores
├── models/          # checkpoint-best.pth, checkpoint-last.pth
├── logs/            # training.log
└── config_copy.yml  # Copy of the configuration used
```
