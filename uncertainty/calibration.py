"""
calibration.py
--------------
Model calibration: does a model's confidence actually reflect its accuracy?

A well-calibrated model means:
    When it says 90% confidence → it's correct ~90% of the time.
    When it says 50% confidence → it's correct ~50% of the time.

We measure this with:
  1. ECE (Expected Calibration Error) — scalar summary of miscalibration
  2. Reliability data — binned confidence vs accuracy, used for plotting

ECE formula:
    ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|

Where B_b is the set of predictions in confidence bin b.
"""

import numpy as np
from typing import Tuple, List


def compute_reliability_data(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Bin predictions by confidence and compute accuracy per bin.

    Args:
        confidences: Max predicted probability per sample (N,), values in [0,1]
        correct:     Boolean array, True if prediction was correct (N,)
        n_bins:      Number of equal-width bins in [0, 1]

    Returns:
        dict with:
            bin_centers:    Center of each confidence bin (n_bins,)
            bin_accuracies: Fraction correct in each bin (n_bins,)
            bin_confidences: Mean confidence in each bin (n_bins,)
            bin_counts:     Number of samples per bin (n_bins,)
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers     = []
    bin_accuracies  = []
    bin_confidences = []
    bin_counts      = []

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        # Include right edge only for last bin
        if i < n_bins - 1:
            mask = (confidences >= low) & (confidences < high)
        else:
            mask = (confidences >= low) & (confidences <= high)

        count = mask.sum()
        bin_counts.append(count)
        bin_centers.append((low + high) / 2)

        if count > 0:
            bin_accuracies.append(correct[mask].mean())
            bin_confidences.append(confidences[mask].mean())
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append((low + high) / 2)

    return {
        "bin_centers":     np.array(bin_centers),
        "bin_accuracies":  np.array(bin_accuracies),
        "bin_confidences": np.array(bin_confidences),
        "bin_counts":      np.array(bin_counts),
        "n_bins":          n_bins,
    }


def compute_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    Lower ECE = better calibrated model.
    Perfect calibration = ECE of 0.0.
    A naive model that always says 50% has ECE ~ 0.5.

    Args:
        confidences: Max predicted probability per sample (N,)
        correct:     Boolean correctness array (N,)
        n_bins:      Number of bins for calibration curve

    Returns:
        ece: Scalar float, weighted average gap between confidence and accuracy
    """
    rel_data = compute_reliability_data(confidences, correct, n_bins)
    n_total  = len(confidences)

    ece = 0.0
    for i in range(n_bins):
        count = rel_data["bin_counts"][i]
        if count > 0:
            gap  = abs(rel_data["bin_accuracies"][i] - rel_data["bin_confidences"][i])
            ece += (count / n_total) * gap

    return float(ece)


def compute_overconfidence_score(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Measure tendency to be overconfident (confidence > accuracy).

    Positive score → model is overconfident (bad).
    Negative score → model is underconfident (less common).
    Zero → well calibrated.

    Args:
        confidences: Max predicted probability per sample (N,)
        correct:     Boolean correctness array (N,)
        n_bins:      Number of bins

    Returns:
        overconfidence_score: Signed scalar
    """
    rel_data = compute_reliability_data(confidences, correct, n_bins)
    n_total  = len(confidences)

    score = 0.0
    for i in range(n_bins):
        count = rel_data["bin_counts"][i]
        if count > 0:
            # Positive when confidence > accuracy (overconfident)
            gap   = rel_data["bin_confidences"][i] - rel_data["bin_accuracies"][i]
            score += (count / n_total) * gap

    return float(score)
