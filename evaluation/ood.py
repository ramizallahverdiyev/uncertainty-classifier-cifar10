"""
ood.py
------
Out-of-distribution (OOD) detection.

The experiment:
    Train on MNIST → Test on Fashion-MNIST.
    A well-calibrated model should produce HIGH uncertainty on Fashion-MNIST,
    because those images are structurally alien to what it learned.

We evaluate OOD detection as a binary classification problem:
    In-distribution (MNIST test set) → label 0
    Out-of-distribution (Fashion-MNIST) → label 1

A good uncertainty score should separate these two groups.
Metric: AUROC — higher = uncertainty better detects OOD samples.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from typing import Dict, Tuple


class OODDetector:
    """
    Evaluates how well an uncertainty score separates in- vs out-of-distribution data.

    Args:
        in_dist_uncertainty:  Uncertainty scores for in-distribution samples (N_in,)
        ood_uncertainty:      Uncertainty scores for OOD samples (N_ood,)
        method:               Name of uncertainty method used (for logging)
    """

    def __init__(
        self,
        in_dist_uncertainty: np.ndarray,
        ood_uncertainty: np.ndarray,
        method: str = "entropy",
    ):
        self.in_dist  = in_dist_uncertainty
        self.ood      = ood_uncertainty
        self.method   = method

        # Build binary labels: 0 = in-dist, 1 = OOD
        self.scores = np.concatenate([in_dist_uncertainty, ood_uncertainty])
        self.labels = np.concatenate([
            np.zeros(len(in_dist_uncertainty)),
            np.ones(len(ood_uncertainty)),
        ])

    def compute_auroc(self) -> float:
        """
        AUROC of uncertainty as an OOD detector.

        AUROC = 0.5 → random (uncertainty can't tell OOD from in-dist)
        AUROC = 1.0 → perfect (OOD always has higher uncertainty)

        Returns:
            auroc: float in [0, 1]
        """
        return float(roc_auc_score(self.labels, self.scores))

    def compute_roc_curve(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (fpr, tpr, thresholds) for plotting the ROC curve.
        """
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        return fpr, tpr, thresholds

    def summary(self) -> dict:
        """
        Full OOD detection report.

        Returns:
            dict with all key statistics
        """
        auroc = self.compute_auroc()

        return {
            "method":                    self.method,
            "auroc":                     auroc,
            "mean_uncertainty_in_dist":  float(self.in_dist.mean()),
            "mean_uncertainty_ood":      float(self.ood.mean()),
            "std_uncertainty_in_dist":   float(self.in_dist.std()),
            "std_uncertainty_ood":       float(self.ood.std()),
            "n_in_dist":                 len(self.in_dist),
            "n_ood":                     len(self.ood),
            "separation":                float(self.ood.mean() - self.in_dist.mean()),
        }

    def print_summary(self) -> None:
        """Pretty-print the OOD detection summary."""
        s = self.summary()
        print(f"\n{'='*50}")
        print(f"  OOD Detection Report — {s['method'].upper()}")
        print(f"{'='*50}")
        print(f"  AUROC:               {s['auroc']:.4f}")
        print(f"  In-dist uncertainty: {s['mean_uncertainty_in_dist']:.4f} ± {s['std_uncertainty_in_dist']:.4f}")
        print(f"  OOD uncertainty:     {s['mean_uncertainty_ood']:.4f} ± {s['std_uncertainty_ood']:.4f}")
        print(f"  Separation (gap):    {s['separation']:.4f}")
        print(f"  Samples in-dist:     {s['n_in_dist']:,}")
        print(f"  Samples OOD:         {s['n_ood']:,}")
        print(f"{'='*50}\n")
