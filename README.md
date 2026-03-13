# Uncertainty Classifier — CIFAR-10
**An ML classifier that knows when it doesn't know.**

Most machine learning models always output a prediction — even when they are guessing. This project builds a classifier that quantifies its own uncertainty and can reject unreliable predictions rather than output them blindly.

```
Prediction:   cat
Confidence:   0.61
Entropy:      0.43
Uncertainty:  Medium
Decision:     Accept prediction

Prediction:   dog
Confidence:   0.38
Entropy:      0.79
Uncertainty:  High
Decision:     Reject prediction
```

**Core research question:** Can we detect when an ML model is likely wrong — before we act on its prediction?

---

## Results

These are the actual results from a trained ResNet CNN on CIFAR-10:

| Metric | Value | What it means |
|---|---|---|
| Test Accuracy | **90.31%** | Strong baseline on a hard 10-class dataset |
| Total Errors | **969 / 10,000** | Real error volume to work with |
| ECE | **0.040** | Well-calibrated confidence (< 0.05 is good) |
| Uncertainty AUROC | **0.913** | Entropy correctly identifies 91.3% of errors |
| Selective Acc @ 80% coverage | **97.54%** | +7.2pp gain by rejecting uncertain predictions |
| OOD AUROC (SVHN) | **0.876** | Strong distribution-shift detection with no OOD training |
| Mean entropy — correct | **0.054** | Low; model is confident on correct predictions |
| Mean entropy — wrong | **0.315** | 5.8× higher; model is uncertain on its mistakes |

---

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Running the Project](#running-the-project)
- [Module Reference](#module-reference)
- [Configuration](#configuration)
- [Key Concepts](#key-concepts)
- [Expected Results](#expected-results)
- [Outputs](#outputs)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)

---

## Overview

The project is built in four layers that stack on top of each other:

| Layer | What it does |
|---|---|
| **Baseline ResNet CNN** | ResNet-style classifier trained on CIFAR-10. Achieves ~90% accuracy with uncertainty-ready dropout layers built in. |
| **Softmax Entropy** | Extracts uncertainty from a single forward pass using the spread of the probability distribution. |
| **Monte Carlo Dropout** | Runs 50 stochastic forward passes with dropout active. Variance across runs quantifies epistemic uncertainty. |
| **Selective Classification** | Applies a reject threshold — uncertain predictions are withheld instead of output blindly. |

A final experiment tests the system on **SVHN** (Google Street View House Numbers) as out-of-distribution data. A model trained on CIFAR-10 natural images should flag digit photographs as uncertain — and it does, with AUROC = 0.876.

---

## Project Structure

```
uncertainty-classifier-cifar10/
│
├── configs/
│   ├── base_config.yaml          # All hyperparameters and paths
│   └── ood_config.yaml           # OOD experiment settings (SVHN)
│
├── data/
│   ├── loader.py                 # Download, split, DataLoader factory
│   └── transforms.py             # Normalization + augmentation per dataset
│
├── models/
│   ├── cnn.py                    # ResNet-style CNN with dropout layers
│   └── mc_dropout.py             # MC Dropout inference wrapper
│
├── uncertainty/
│   ├── entropy.py                # Softmax entropy computation
│   ├── mc_estimator.py           # Full-dataset MC Dropout runner
│   └── calibration.py            # ECE score, reliability diagram data
│
├── evaluation/
│   ├── selective.py              # Reject option, threshold logic
│   ├── metrics.py                # Coverage, selective accuracy, AUROC
│   └── ood.py                    # OOD detection evaluation
│
├── visualization/
│   ├── plots.py                  # Confidence histograms, training curves
│   ├── reliability.py            # Reliability diagram renderer
│   └── coverage_curve.py         # Coverage vs accuracy + OOD distributions
│
├── training/
│   ├── trainer.py                # Training and validation loops
│   └── callbacks.py              # Early stopping, model checkpointing
│
├── notebooks/
│   ├── 01_baseline.ipynb         # Load model, visualise samples, expose overconfidence
│   ├── 02_uncertainty.ipynb      # Entropy + MC Dropout analysis
│   ├── 03_selective.ipynb        # Selective classification experiments
│   └── 04_ood.ipynb              # OOD detection with SVHN
│
├── outputs/                      # Auto-generated (git-ignored)
│   ├── checkpoints/              # Saved model weights (.pth)
│   ├── figures/                  # All saved plots (.png)
│   └── results/                  # Metrics as JSON
│
├── tests/
│   ├── test_model.py             # ResNet CNN and MC Dropout unit tests
│   ├── test_entropy.py           # Entropy and calibration unit tests
│   └── test_selective.py         # Selective classifier and OOD tests
│
├── main.py                       # Full pipeline entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

**Requirements:** Python 3.9+

### 1. Clone the repository
```bash
git clone https://github.com/ramizallahverdiyev/uncertainty-classifier-cifar10.git
cd uncertainty-classifier-cifar10
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify installation
```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torchvision; print('Torchvision:', torchvision.__version__)"
```

---

## Quick Start

Run the entire pipeline end-to-end with one command:

```bash
python main.py
```

This will:
1. Download CIFAR-10 automatically to `outputs/data/` (~170MB)
2. Train the ResNet CNN for up to 20 epochs (early stopping enabled)
3. Run softmax entropy and MC Dropout uncertainty estimation (50 passes)
4. Compute calibration (ECE) and plot the reliability diagram
5. Generate the coverage vs accuracy curve
6. Run the OOD experiment with SVHN (~64MB download)
7. Save all figures to `outputs/figures/` and metrics to `outputs/results/`

**Expected runtime:** ~90 minutes on Apple MPS / GPU. Several hours on CPU.

---

## Running the Project

### Full Pipeline
```bash
python main.py
```

All configuration is read from `configs/base_config.yaml`. No command-line arguments needed — edit the YAML to change any setting.

### Notebooks

The notebooks are designed to be run in order after `main.py` has completed training. Notebooks 02–04 load the checkpoint saved by notebook 01.

```bash
pip install jupyter
jupyter notebook notebooks/
```

| Notebook | Purpose | Key output |
|---|---|---|
| `01_baseline.ipynb` | Load checkpoint, visualise CIFAR-10 samples, expose overconfidence | Per-class accuracy, high-confidence wrong predictions |
| `02_uncertainty.ipynb` | Compute entropy and MC Dropout uncertainty, plot distributions | Confidence histogram, reliability diagram, per-sample demo |
| `03_selective.ipynb` | Apply the reject option, sweep thresholds, plot coverage curve | Coverage/accuracy table and curve |
| `04_ood.ipynb` | Test on SVHN, visualise distribution shift | OOD AUROC score, entropy distribution comparison |

### Tests
```bash
# Run all 44 tests
pytest tests/ -v

# Run a specific file
pytest tests/test_model.py -v

# With coverage report
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term-missing
```

**Current test status: 44/44 passing.**

---

## Module Reference

### data/

#### `loader.py`
Core functions: `get_dataloaders()`, `get_ood_dataloader()`

Downloads and prepares CIFAR-10 or SVHN. Splits the training set into train/val with a reproducible random seed. Validation always uses test transforms (no augmentation).

```python
from data import get_dataloaders, get_ood_dataloader

train_loader, val_loader, test_loader = get_dataloaders(
    dataset_name='cifar10',
    data_dir='./outputs/data',
    val_split=0.1,
    batch_size=128,
)

ood_loader = get_ood_dataloader(
    ood_dataset_name='svhn',
    n_samples=2000,
)
```

#### `transforms.py`

| Split | Transforms |
|---|---|
| Train | RandomCrop(32, pad=4) → RandomHorizontalFlip → ColorJitter → ToTensor → Normalize |
| Val / Test | ToTensor → Normalize |

CIFAR-10 normalization: `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)`

---

### models/

#### `cnn.py` — ResNet-style CNN

```
Stem:    Conv2d(3→64) → BN → ReLU
Layer 1: ResBlock(64→64) × 2
Layer 2: ResBlock(64→128, stride=2) → ResBlock(128→128)    [32→16]
Layer 3: ResBlock(128→256, stride=2) → ResBlock(256→256)   [16→8]
         GlobalAvgPool → Dropout(0.3) → FC(256→512) → ReLU → Dropout(0.3) → FC(512→10)
Output:  logits (10,)
Parameters: 2,911,818
```

Dropout layers are always present in the architecture. The MC Dropout wrapper activates them at inference time without modifying this file.

```python
from models import CNN

model = CNN(input_channels=3, num_classes=10, dropout_rate=0.3, hidden_dim=512)
logits = model(images)               # raw logits
probs  = model.predict_proba(images) # softmax probabilities
print(model.count_parameters())      # 2,911,818
```

#### `mc_dropout.py` — MCDropoutWrapper

The `_enable_dropout()` method calls `model.eval()` (freezing BatchNorm), then sets only `Dropout` layers back to `.train()`.

```python
from models import MCDropoutWrapper

mc_model = MCDropoutWrapper(model, n_samples=50)
mean_probs, variance = mc_model(images)

# Also available as:
mean_probs, variance = mc_model.predict(images)
```

---

### uncertainty/

#### `entropy.py`
Softmax entropy from a single forward pass, normalised to [0, 1].

```python
from uncertainty.entropy import compute_normalized_entropy

entropy = compute_normalized_entropy(probs)  # 0.0 = certain, 1.0 = uniform
```

Formula: **H(p) = −Σ pᵢ · log(pᵢ)**, normalised by log(10).

#### `mc_estimator.py` — MCEstimator
Runs MC Dropout over a full DataLoader. Returns per-sample results.

```python
from uncertainty import MCEstimator

estimator = MCEstimator(model, n_samples=50, device='mps')
results = estimator.run(test_loader)
# keys: labels, predictions, mean_probs, mean_variance,
#       entropy, normalized_entropy, correct
```

#### `calibration.py`

```python
from uncertainty import compute_ece

ece = compute_ece(confidences, correct, n_bins=10)
# ECE = 0.0 is perfect calibration.
# This model achieves ECE = 0.040.
```

---

### training/

#### `trainer.py` — Trainer
```python
from training import Trainer, EarlyStopping, ModelCheckpoint

trainer = Trainer(model, optimizer, scheduler, device='mps', callbacks=[...])
history = trainer.train(train_loader, val_loader, epochs=20)
```

#### `callbacks.py`
- `EarlyStopping(patience=10)` — stops if val loss does not improve for 10 consecutive epochs
- `ModelCheckpoint(...)` — saves weights whenever val loss reaches a new best

---

### evaluation/

#### `selective.py` — SelectiveClassifier

```python
from evaluation import SelectiveClassifier

sel = SelectiveClassifier(
    uncertainty_scores=entropy_array,
    predictions=pred_array,
    labels=label_array,
    method='entropy',
)

results = sel.evaluate_at_coverages([1.0, 0.9, 0.8, 0.7, 0.6])
```

**Coverage:** fraction of predictions accepted.
**Selective Accuracy:** accuracy computed only on accepted predictions.

At 80% coverage this model reaches **97.54% accuracy** (+7.23pp over baseline).

#### `metrics.py`

```python
from evaluation import compute_all_metrics, coverage_accuracy_curve

metrics = compute_all_metrics(labels, predictions, uncertainty, confidences)
curve   = coverage_accuracy_curve(labels, predictions, uncertainty)
```

**Uncertainty AUROC:** treats wrong predictions as positives and uncertainty scores as the detector. AUROC = 1.0 means uncertainty perfectly identifies every error. This model achieves **0.913**.

#### `ood.py` — OODDetector

```python
from evaluation import OODDetector

detector = OODDetector(
    in_dist_uncertainty=cifar10_entropy,
    ood_uncertainty=svhn_entropy,
    method='entropy',
)
auroc = detector.compute_auroc()  # 0.876
```

---

### visualization/

All plot functions accept numpy arrays and save to disk. They never call the model directly.

```python
from visualization import (
    plot_confidence_histogram,
    plot_uncertainty_vs_accuracy,
    plot_training_history,
    plot_reliability_diagram,
    plot_coverage_accuracy_curve,
    plot_ood_distributions,
)
```

---

## Configuration

All settings live in `configs/base_config.yaml`.

```yaml
project:
  name: uncertainty-classifier-cifar10
  seed: 42
  device: auto       # auto | cpu | cuda | mps

data:
  dataset: cifar10
  data_dir: ./outputs/data
  val_split: 0.1
  batch_size: 128
  num_workers: 2

model:
  name: resnet_cifar
  input_channels: 3
  num_classes: 10
  dropout_rate: 0.3
  hidden_dim: 512

training:
  epochs: 20
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: adam
  scheduler: cosine
  checkpoint_dir: ./outputs/checkpoints
  early_stopping_patience: 10

uncertainty:
  mc_dropout_samples: 50

selective:
  coverage_targets:
    - 1.0
    - 0.9
    - 0.8
    - 0.7
    - 0.6
```

`configs/ood_config.yaml` configures SVHN as the OOD dataset. SVHN shares the same 32×32 RGB format as CIFAR-10 but contains photographs of house number digits rather than natural scene objects — making it a clean test of semantic rather than format-based OOD detection.

---

## Key Concepts

### Softmax Entropy
**H(p) = −Σ pᵢ · log(pᵢ)**, normalised to [0, 1] by dividing by log(10).

| Distribution | Example | Entropy |
|---|---|---|
| Certain | [0.92, 0.03, 0.02, ...] | ≈ 0.0 |
| Mixed | [0.45, 0.30, 0.15, ...] | medium |
| Uniform | [0.10, 0.10, 0.10, ...] | 1.0 (maximum) |

A score of 0 means the model assigns all probability mass to one class. A score of 1 means it is completely undecided.

### Monte Carlo Dropout
Keeps dropout active at inference time and runs N=50 stochastic forward passes. Each pass produces a slightly different prediction due to random neuron masking. High variance across passes signals epistemic uncertainty — the model is unsure about the input itself.

```
Pass 1 → [0.61, 0.22, 0.11, ...]
Pass 2 → [0.34, 0.41, 0.18, ...]   ← disagreement → high variance → uncertain
Pass 3 → [0.48, 0.31, 0.15, ...]
```

### Selective Classification
```python
if uncertainty > threshold:
    decision = "Reject"   # flag for human review
else:
    decision = "Accept"   # output prediction
```

This creates a coverage vs accuracy tradeoff. As the threshold tightens, fewer predictions are accepted, but the accepted ones are more reliable. On CIFAR-10 the tradeoff is visible and meaningful — there is no coverage level where rejection makes accuracy worse.

### ECE — Expected Calibration Error
Measures whether confidence scores match actual accuracy. A perfectly calibrated model that says "90% confident" is correct exactly 90% of the time. This model achieves ECE = 0.040, falling within the well-calibrated range of < 0.05 for CIFAR-10.

### OOD Detection
The model was trained only on CIFAR-10 (natural photographs). When shown SVHN images (digit photos it has never seen), it has no learned representation for the content and produces high entropy. This entropy signal alone achieves AUROC = 0.876 with zero OOD-specific training.

---

## Expected Results

Trained for 20 epochs on Apple MPS (M-series). Results are reproducible with `seed: 42`.

| Metric | Actual result | Typical range |
|---|---|---|
| Test Accuracy | **90.31%** | 88–92% |
| ECE | **0.040** | 0.03–0.07 |
| Uncertainty AUROC | **0.913** | 0.75–0.92 |
| Selective Accuracy @ 90% coverage | **94.68%** | 93–96% |
| Selective Accuracy @ 80% coverage | **97.54%** | 95–98% |
| OOD AUROC (SVHN) | **0.876** | 0.80–0.92 |
| Mean entropy — correct predictions | **0.054** | 0.04–0.15 |
| Mean entropy — wrong predictions | **0.315** | 0.25–0.45 |

### Selective Classification Table

| Coverage | Accepted | Rejected | Selective Accuracy | Gain vs Baseline |
|---|---|---|---|---|
| 100% | 9,999 | 1 | 90.31% | — |
| 90% | 9,000 | 1,000 | 94.68% | +4.37pp |
| **80%** | **8,000** | **2,000** | **97.54%** | **+7.23pp** |
| 70% | 7,000 | 3,000 | 98.84% | +8.53pp |
| 60% | 6,000 | 4,000 | 99.47% | +9.16pp |

---

## Outputs

After running `python main.py`:

```
outputs/
├── checkpoints/
│   └── best_model.pth
│
├── figures/
│   ├── training_history.png                # Loss and accuracy over 20 epochs
│   ├── confidence_histogram.png            # Confidence: correct vs wrong
│   ├── reliability_diagram.png             # Calibration plot (ECE = 0.040)
│   ├── uncertainty_vs_accuracy_entropy.png # Accuracy drops as entropy rises
│   ├── uncertainty_vs_accuracy_variance.png
│   ├── coverage_accuracy_curve.png         # Main result: coverage vs accuracy
│   └── ood_distributions.png              # CIFAR-10 vs SVHN entropy distributions
│
└── results/
    └── final_results.json
```

`final_results.json` structure:
```json
{
  "baseline_accuracy": 0.9031,
  "ece": 0.0315,
  "ood_auroc": 0.8755,
  "selective_entropy": [
    {"coverage": 1.0, "selective_accuracy": 0.9031, "n_accepted": 9999, "n_rejected": 1},
    {"coverage": 0.9, "selective_accuracy": 0.9468, "n_accepted": 9000, "n_rejected": 1000},
    {"coverage": 0.8, "selective_accuracy": 0.9754, "n_accepted": 8000, "n_rejected": 2000},
    {"coverage": 0.7, "selective_accuracy": 0.9884, "n_accepted": 7000, "n_rejected": 3000},
    {"coverage": 0.6, "selective_accuracy": 0.9947, "n_accepted": 6000, "n_rejected": 4000}
  ],
  "metrics": {
    "accuracy": 0.9031,
    "auroc_uncertainty": 0.9126,
    "mean_uncertainty_correct": 0.0545,
    "mean_uncertainty_wrong": 0.3145,
    "n_total": 10000,
    "n_correct": 9031,
    "n_wrong": 969
  }
}
```

---

## Tests

The test suite covers all core modules with 44 unit tests.

```bash
pytest tests/ -v
# 44 passed in 5.84s
```

| File | Tests | Coverage |
|---|---|---|
| `test_entropy.py` | 14 | Entropy computation, normalisation, ECE, reliability diagram |
| `test_model.py` | 10 | ResNet architecture, output shapes, MC Dropout predict method |
| `test_selective.py` | 20 | Threshold logic, coverage targets, AUROC, OOD detection |

Notable tests:
- `test_mc_dropout_produces_variance` — verifies that 20 stochastic passes produce non-zero variance
- `test_find_threshold_for_full_coverage` — verifies 100% coverage threshold accepts all samples
- `test_auroc_separable_uncertainty` — verifies AUROC = 1.0 when uncertainty perfectly separates errors
- `test_coverage_accuracy_curve_monotone` — verifies that accuracy strictly increases as coverage decreases

---

## Troubleshooting

**CIFAR-10 download is slow or fails**
The dataset is ~170MB. If the download fails, manually download from https://www.cs.toronto.edu/~kriz/cifar.html and place the extracted folder in `outputs/data/`.

**SVHN download fails**
SVHN (~64MB) is hosted on Stanford servers which can be temporarily unavailable. Try again after a few minutes. To skip OOD entirely, comment out Step 9 in `main.py`.

**Training is slow on CPU**
Each epoch takes ~4 minutes on Apple MPS and significantly longer on CPU. Reduce `epochs` to 10–15 in the config for a faster run at the cost of some accuracy.

**Accuracy below 80% after training**
Training did not converge fully. Ensure `learning_rate: 0.001`, `early_stopping_patience: 10`, and `epochs: 20` or higher. The model should reach 84% by epoch 5 and 90%+ by epoch 17.

**CUDA out of memory**
Reduce `batch_size` in `configs/base_config.yaml` from 128 to 64 or 32.

**Slow MC Dropout inference**
Reduce `mc_dropout_samples` from 50 to 20. Results will be noisier but inference will be ~2.5× faster.

**Import errors in notebooks**
Run `jupyter notebook` from the project root directory, not from inside `notebooks/`. Alternatively add this to the top of any notebook cell:
```python
import sys
sys.path.insert(0, '..')
```
