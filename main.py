"""
main.py
-------
Entry point. Runs the full pipeline:

    1. Load config
    2. Load data
    3. Train baseline CNN
    4. Evaluate with softmax entropy
    5. Evaluate with MC Dropout
    6. Selective classification (reject option)
    7. OOD detection experiment
    8. Save all results and figures

Run:
    python main.py
"""

import os
import yaml
import json
import random
import numpy as np
import torch
import torch.optim as optim

from data import get_dataloaders, get_ood_dataloader
from models import CNN
from training import Trainer, EarlyStopping, ModelCheckpoint
from uncertainty import MCEstimator, compute_uncertainty_softmax, compute_ece, compute_reliability_data
from evaluation import SelectiveClassifier, OODDetector, compute_all_metrics, coverage_accuracy_curve
from visualization import (
    plot_confidence_histogram,
    plot_uncertainty_vs_accuracy,
    plot_training_history,
    plot_reliability_diagram,
    plot_coverage_accuracy_curve,
    plot_ood_distributions,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def load_config(path: str = "configs/base_config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> str:
    if preference == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return preference


def save_results(results: dict, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[Results] Saved → {path}")


# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────

def main():
    # 1. Config & setup
    cfg    = load_config()
    seed   = cfg["project"]["seed"]
    device = get_device(cfg["project"]["device"])
    set_seed(seed)

    fig_dir     = cfg["visualization"]["figures_dir"]
    results_dir = cfg["results"]["results_dir"]
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  Uncertainty Classifier — {cfg['project']['name']}")
    print(f"  Device: {device} | Seed: {seed}")
    print(f"{'='*55}\n")

    # 2. Data
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name = cfg["data"]["dataset"],
        data_dir     = cfg["data"]["data_dir"],
        val_split    = cfg["data"]["val_split"],
        batch_size   = cfg["data"]["batch_size"],
        num_workers  = cfg["data"]["num_workers"],
        seed         = seed,
    )

    # 3. Model
    model = CNN(
        input_channels = cfg["model"]["input_channels"],
        num_classes    = cfg["model"]["num_classes"],
        dropout_rate   = cfg["model"]["dropout_rate"],
        hidden_dim     = cfg["model"]["hidden_dim"],
    )
    print(f"[Model] Parameters: {model.count_parameters():,}")

    # 4. Training
    optimizer = optim.Adam(
        model.parameters(),
        lr           = cfg["training"]["learning_rate"],
        weight_decay = cfg["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"]
    )

    callbacks = [
        EarlyStopping(patience=cfg["training"]["early_stopping_patience"]),
        ModelCheckpoint(
            checkpoint_dir = cfg["training"]["checkpoint_dir"],
            filename       = "best_model.pth",
            monitor        = "val_loss",
        ),
    ]

    trainer = Trainer(model, optimizer, scheduler, device=device, callbacks=callbacks)
    history = trainer.train(train_loader, val_loader, epochs=cfg["training"]["epochs"])

    # Load best checkpoint
    callbacks[1].load_best(model, device=device)

    # Plot training history
    plot_training_history(history, save_path=f"{fig_dir}/training_history.png")

    # 5. Softmax Uncertainty on test set
    print("\n[Step 5] Softmax uncertainty estimation...")
    mc_estimator = MCEstimator(
        model     = model,
        n_samples = cfg["uncertainty"]["mc_dropout_samples"],
        device    = device,
    )
    mc_results = mc_estimator.run(test_loader)

    # Compute softmax-only uncertainty (single forward pass) via max_prob
    confidences = mc_results["mean_probs"].max(axis=1)

    # 6. Calibration
    print("\n[Step 6] Calibration analysis...")
    ece = compute_ece(confidences, mc_results["correct"])
    print(f"  ECE: {ece:.4f}")

    plot_reliability_diagram(
        confidences, mc_results["correct"],
        save_path=f"{fig_dir}/reliability_diagram.png",
    )
    plot_confidence_histogram(
        confidences, mc_results["correct"],
        save_path=f"{fig_dir}/confidence_histogram.png",
    )

    # 7. MC Dropout uncertainty plots
    plot_uncertainty_vs_accuracy(
        mc_results["normalized_entropy"], mc_results["correct"],
        method="entropy",
        save_path=f"{fig_dir}/uncertainty_vs_accuracy_entropy.png",
    )
    plot_uncertainty_vs_accuracy(
        mc_results["mean_variance"], mc_results["correct"],
        method="variance",
        save_path=f"{fig_dir}/uncertainty_vs_accuracy_variance.png",
    )

    # 8. Selective Classification
    print("\n[Step 8] Selective classification...")

    # Using entropy as uncertainty signal
    sel_entropy = SelectiveClassifier(
        uncertainty_scores = mc_results["normalized_entropy"],
        predictions        = mc_results["predictions"],
        labels             = mc_results["labels"],
        method             = "entropy",
    )
    entropy_results = sel_entropy.evaluate_at_coverages(cfg["selective"]["coverage_targets"])

    # Using MC variance as uncertainty signal
    sel_variance = SelectiveClassifier(
        uncertainty_scores = mc_results["mean_variance"],
        predictions        = mc_results["predictions"],
        labels             = mc_results["labels"],
        method             = "variance",
    )

    # Coverage vs accuracy curve
    curve_entropy  = coverage_accuracy_curve(
        mc_results["labels"], mc_results["predictions"], mc_results["normalized_entropy"]
    )
    curve_variance = coverage_accuracy_curve(
        mc_results["labels"], mc_results["predictions"], mc_results["mean_variance"]
    )

    plot_coverage_accuracy_curve(
        coverage          = curve_entropy["coverage"],
        selective_accuracy = curve_entropy["selective_accuracy"],
        baseline_accuracy  = curve_entropy["baseline_accuracy"],
        method            = "entropy",
        extra_curves      = [{
            "coverage":  curve_variance["coverage"],
            "accuracy":  curve_variance["selective_accuracy"],
            "label":     "Selective (variance)",
        }],
        save_path         = f"{fig_dir}/coverage_accuracy_curve.png",
    )

    # 9. OOD Experiment
    print("\n[Step 9] OOD detection (SVHN)...")
    ood_cfg = load_config("configs/ood_config.yaml")

    ood_loader = get_ood_dataloader(
        ood_dataset_name = ood_cfg["data"]["ood_dataset"],
        data_dir         = cfg["data"]["data_dir"],
        batch_size       = cfg["data"]["batch_size"],
        n_samples        = ood_cfg["ood"]["n_samples"],
        seed             = seed,
    )
    ood_results = mc_estimator.run(ood_loader)

    ood_detector = OODDetector(
        in_dist_uncertainty = mc_results["normalized_entropy"],
        ood_uncertainty     = ood_results["normalized_entropy"],
        method              = "entropy",
    )
    ood_detector.print_summary()

    plot_ood_distributions(
        in_dist_uncertainty = mc_results["normalized_entropy"],
        ood_uncertainty     = ood_results["normalized_entropy"],
        method              = "entropy",
        auroc               = ood_detector.compute_auroc(),
        save_path           = f"{fig_dir}/ood_distributions.png",
    )

    # 10. Save all results
    all_results = {
        "baseline_accuracy": float(mc_results["correct"].mean()),
        "ece":               ece,
        "ood_auroc":         ood_detector.compute_auroc(),
        "selective_entropy": [
            {k: v for k, v in r.items() if k != "accepted_mask"}
            for r in entropy_results
        ],
        "metrics": compute_all_metrics(
            mc_results["labels"],
            mc_results["predictions"],
            mc_results["normalized_entropy"],
            confidences,
        ),
    }
    save_results(all_results, f"{results_dir}/final_results.json")

    print(f"\n{'='*55}")
    print(f"  Pipeline complete!")
    print(f"  Figures → {fig_dir}/")
    print(f"  Results → {results_dir}/final_results.json")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
