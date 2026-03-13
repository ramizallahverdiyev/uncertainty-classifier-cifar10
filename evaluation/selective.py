"""
selective.py
------------
Selective classification: the "reject option."

The core idea:
    If the model is uncertain → reject the prediction (abstain).
    If the model is confident → accept and output the prediction.

This creates a coverage vs accuracy tradeoff:
    - At threshold = 0   → accept everything → coverage 100%, accuracy = baseline
    - At threshold = 0.5 → reject uncertain samples → lower coverage, higher accuracy
    - At threshold = 1.0 → reject everything → coverage 0%

Key metric:
    selective_accuracy = correct / accepted   (only on accepted predictions)
    coverage = accepted / total
"""

import numpy as np
from typing import Tuple, List


class SelectiveClassifier:
    """
    Wraps MC Dropout or softmax uncertainty output and applies a reject threshold.

    Args:
        uncertainty_scores: Per-sample uncertainty (N,) — higher = more uncertain
        predictions:        Predicted class per sample (N,)
        labels:             True class labels (N,)
        method:             Name of the uncertainty method (for logging)
    """

    def __init__(
        self,
        uncertainty_scores: np.ndarray,
        predictions: np.ndarray,
        labels: np.ndarray,
        method: str = "entropy",
    ):
        self.uncertainty = uncertainty_scores
        self.predictions = predictions
        self.labels      = labels
        self.method      = method
        self.n           = len(labels)

    def apply_threshold(self, threshold: float) -> dict:
        """
        Accept predictions where uncertainty < threshold, reject otherwise.

        Args:
            threshold: Uncertainty cutoff in [0, 1]

        Returns:
            dict with coverage, selective_accuracy, n_accepted, n_rejected, accepted_mask
        """
        accepted_mask = self.uncertainty < threshold  # (N,) boolean

        n_accepted = accepted_mask.sum()
        n_rejected = self.n - n_accepted
        coverage   = n_accepted / self.n

        if n_accepted == 0:
            selective_accuracy = 0.0
        else:
            selective_accuracy = (
                (self.predictions[accepted_mask] == self.labels[accepted_mask]).sum()
                / n_accepted
            )

        return {
            "threshold":           threshold,
            "coverage":            float(coverage),
            "selective_accuracy":  float(selective_accuracy),
            "n_accepted":          int(n_accepted),
            "n_rejected":          int(n_rejected),
            "accepted_mask":       accepted_mask,
            "method":              self.method,
        }

    def sweep_thresholds(self, n_points: int = 100) -> List[dict]:
        """
        Sweep thresholds from 0 to max uncertainty and collect results.
        Used to plot the coverage vs accuracy curve.

        Args:
            n_points: Number of threshold values to evaluate

        Returns:
            List of result dicts from apply_threshold
        """
        thresholds = np.linspace(0.0, self.uncertainty.max(), n_points)
        return [self.apply_threshold(t) for t in thresholds]

    def evaluate_at_coverages(self, target_coverages: List[float]) -> List[dict]:
        """
        Find the threshold that achieves each target coverage, then report metrics.

        Args:
            target_coverages: List of desired coverage values, e.g. [1.0, 0.9, 0.8]

        Returns:
            List of result dicts, one per target coverage
        """
        results = []
        for target in target_coverages:
            threshold = find_threshold_for_coverage(
                self.uncertainty, target_coverage=target
            )
            result = self.apply_threshold(threshold)
            result["target_coverage"] = target
            results.append(result)
        return results


def find_threshold_for_coverage(
    uncertainty: np.ndarray,
    target_coverage: float,
) -> float:
    """
    Binary search for the uncertainty threshold that achieves target_coverage.

    Args:
        uncertainty_scores: Per-sample uncertainty (N,)
        target_coverage:    Desired fraction of samples to accept (0 to 1)

    Returns:
        threshold: Uncertainty value to use as cutoff
    """
    # Threshold = the (target_coverage)-th quantile of the uncertainty distribution
    # Samples below this quantile are accepted
    if target_coverage >= 1.0:
        return float(uncertainty.max()) + 1e-8  # ensure ALL samples pass
    n = len(uncertainty)
    n_accept = int(np.ceil(target_coverage * n))
    sorted_u = np.sort(uncertainty) # ascending order   
    return float(sorted_u[n_accept - 1]) + 1e-8
