"""
metrics.py
----------
Evaluation metrics beyond standard accuracy.

Covers:
  - Standard classification metrics (accuracy, precision, recall, F1)
  - Selective classification metrics (coverage, selective accuracy)
  - AUROC for uncertainty as a binary wrong/right detector
  - Full coverage vs accuracy curve
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from typing import List, Dict


def compute_all_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    uncertainty_scores: np.ndarray,
    confidences: np.ndarray,
) -> dict:
    """
    Full metrics report for the uncertainty-aware classifier.

    Args:
        labels:             True class labels (N,)
        predictions:        Predicted class labels (N,)
        uncertainty_scores: Per-sample uncertainty (N,) — higher = more uncertain
        confidences:        Max softmax probability per sample (N,)

    Returns:
        dict with all scalar metrics
    """
    correct = (predictions == labels)

    # --- Standard metrics ---
    accuracy  = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="macro", zero_division=0)
    recall    = recall_score(labels, predictions, average="macro", zero_division=0)
    f1        = f1_score(labels, predictions, average="macro", zero_division=0)

    # --- Uncertainty as error detector ---
    # AUROC: can uncertainty distinguish wrong from right predictions?
    # High uncertainty should → wrong prediction (label=1 for wrong)
    wrong = (~correct).astype(int)
    try:
        auroc = roc_auc_score(wrong, uncertainty_scores)
    except ValueError:
        auroc = float("nan")  # Only one class present

    # --- Mean uncertainty by correctness ---
    mean_uncertainty_correct = uncertainty_scores[correct].mean() if correct.any() else float("nan")
    mean_uncertainty_wrong   = uncertainty_scores[~correct].mean() if (~correct).any() else float("nan")

    return {
        "accuracy":                    float(accuracy),
        "precision_macro":             float(precision),
        "recall_macro":                float(recall),
        "f1_macro":                    float(f1),
        "auroc_uncertainty":           float(auroc),
        "mean_uncertainty_correct":    float(mean_uncertainty_correct),
        "mean_uncertainty_wrong":      float(mean_uncertainty_wrong),
        "n_total":                     int(len(labels)),
        "n_correct":                   int(correct.sum()),
        "n_wrong":                     int((~correct).sum()),
    }


def coverage_accuracy_curve(
    labels: np.ndarray,
    predictions: np.ndarray,
    uncertainty_scores: np.ndarray,
    n_points: int = 100,
) -> Dict[str, np.ndarray]:
    """
    Compute the full coverage vs selective accuracy tradeoff curve.

    Sweeps thresholds from "accept all" to "accept none" and records
    coverage and selective accuracy at each point.

    Args:
        labels:             True labels (N,)
        predictions:        Model predictions (N,)
        uncertainty_scores: Per-sample uncertainty (N,)
        n_points:           Number of threshold points to evaluate

    Returns:
        dict with:
            thresholds:           Array of threshold values
            coverage:             Fraction of samples accepted at each threshold
            selective_accuracy:   Accuracy on accepted samples at each threshold
            random_baseline:      Expected accuracy of random rejection (for comparison)
    """
    correct    = (predictions == labels)
    thresholds = np.linspace(0.0, uncertainty_scores.max() + 1e-8, n_points)

    coverages    = []
    accuracies   = []

    for t in thresholds:
        mask = uncertainty_scores < t
        n_accepted = mask.sum()

        coverage = n_accepted / len(labels)
        coverages.append(coverage)

        if n_accepted == 0:
            accuracies.append(float("nan"))
        else:
            accuracies.append(correct[mask].mean())

    coverages  = np.array(coverages)
    accuracies = np.array(accuracies)

    # Random baseline: if we reject randomly, accuracy stays constant
    random_baseline = correct.mean()

    return {
        "thresholds":        thresholds,
        "coverage":          coverages,
        "selective_accuracy": accuracies,
        "random_baseline":   random_baseline,
        "baseline_accuracy": correct.mean(),
    }


def print_metrics_table(results_at_coverages: List[dict]) -> None:
    """
    Pretty-print the coverage vs accuracy table.

    Args:
        results_at_coverages: Output of SelectiveClassifier.evaluate_at_coverages()
    """
    print(f"\n{'Coverage':>10} | {'Sel. Accuracy':>14} | {'Accepted':>9} | {'Rejected':>9} | {'Threshold':>10}")
    print("-" * 62)
    for r in results_at_coverages:
        print(
            f"{r['coverage']:>10.1%} | "
            f"{r['selective_accuracy']:>14.3f} | "
            f"{r['n_accepted']:>9,} | "
            f"{r['n_rejected']:>9,} | "
            f"{r['threshold']:>10.4f}"
        )
    print()
