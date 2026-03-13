"""
coverage_curve.py
-----------------
Coverage vs accuracy tradeoff plots, and OOD distribution comparison.
These are the two most important visualizations in the project.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List


def _save(fig, path, dpi=150):
    if path:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"[Plot] Saved → {path}")
    return fig


def plot_coverage_accuracy_curve(
    coverage: np.ndarray,
    selective_accuracy: np.ndarray,
    baseline_accuracy: float,
    method: str = "entropy",
    extra_curves: Optional[List[dict]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the coverage vs selective accuracy tradeoff curve.

    This is the central result plot of the project.

    Left side  (low coverage) = model only accepts easy samples → high accuracy
    Right side (high coverage, 100%) = model accepts everything → baseline accuracy

    Args:
        coverage:           Coverage values (fraction accepted) (M,)
        selective_accuracy: Accuracy on accepted predictions (M,)
        baseline_accuracy:  Accuracy with no rejection (horizontal baseline)
        method:             Uncertainty method name for legend
        extra_curves:       Optional list of dicts {"coverage", "accuracy", "label"}
                            for comparing multiple methods
        save_path:          Save path

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Baseline: no rejection
    ax.axhline(
        baseline_accuracy, color="gray", linestyle="--", linewidth=1.5,
        label=f"No rejection (baseline = {baseline_accuracy:.3f})",
    )

    # Main curve
    valid = ~np.isnan(selective_accuracy)
    ax.plot(
        coverage[valid] * 100,
        selective_accuracy[valid],
        linewidth=2.5,
        color="#2980b9",
        label=f"Selective ({method})",
    )

    # Extra comparison curves
    if extra_curves:
        colors = ["#e74c3c", "#27ae60", "#8e44ad"]
        for i, curve in enumerate(extra_curves):
            v = ~np.isnan(curve["accuracy"])
            ax.plot(
                curve["coverage"][v] * 100,
                curve["accuracy"][v],
                linewidth=2,
                color=colors[i % len(colors)],
                label=curve["label"],
                linestyle="--",
            )

    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Selective Accuracy")
    ax.set_title("Coverage vs Selective Accuracy")
    ax.set_xlim(0, 100)
    ax.set_ylim(baseline_accuracy - 0.05, 1.01)
    ax.legend()
    ax.grid(alpha=0.3)

    # Annotate: lower coverage → higher accuracy direction
    ax.annotate(
        "← Reject more, gain accuracy",
        xy=(30, baseline_accuracy + 0.01),
        fontsize=9, color="gray",
    )

    fig.tight_layout()
    return _save(fig, save_path)


def plot_ood_distributions(
    in_dist_uncertainty: np.ndarray,
    ood_uncertainty: np.ndarray,
    method: str = "entropy",
    auroc: Optional[float] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare uncertainty distributions for in-distribution vs OOD samples.

    A good uncertainty model should show:
      - In-distribution: low uncertainty, narrow peak near 0
      - OOD: high uncertainty, shifted right toward 1

    Args:
        in_dist_uncertainty: Uncertainty for in-distribution samples (N_in,)
        ood_uncertainty:     Uncertainty for OOD samples (N_ood,)
        method:              Uncertainty method name
        auroc:               AUROC of OOD detection (optional, shown in title)
        save_path:           Save path

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    all_vals = np.concatenate([in_dist_uncertainty, ood_uncertainty])
    bins     = np.linspace(all_vals.min(), all_vals.max(), 50)

    ax.hist(
        in_dist_uncertainty, bins=bins, alpha=0.6,
        color="#3498db", density=True, label=f"In-distribution (CIFAR-10, n={len(in_dist_uncertainty):,})",
    )
    ax.hist(
        ood_uncertainty, bins=bins, alpha=0.6,
        color="#e74c3c", density=True, label=f"OOD (SVHN, n={len(ood_uncertainty):,})",
    )

    ax.axvline(in_dist_uncertainty.mean(), color="#2980b9", linestyle="--",
               linewidth=1.5, label=f"In-dist mean = {in_dist_uncertainty.mean():.3f}")
    ax.axvline(ood_uncertainty.mean(), color="#c0392b", linestyle="--",
               linewidth=1.5, label=f"OOD mean = {ood_uncertainty.mean():.3f}")

    title = f"OOD Detection — {method.capitalize()} Uncertainty"
    if auroc is not None:
        title += f"  (AUROC = {auroc:.3f})"
    ax.set_title(title)
    ax.set_xlabel(f"{method.capitalize()} Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, save_path)
