"""
plots.py
--------
General-purpose visualization functions.

All functions:
  - Accept data arrays as arguments (no model calls inside)
  - Save to disk and optionally show
  - Return the figure object for notebook display
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, List


STYLE = {
    "accept_color": "#2ecc71",   # green
    "reject_color": "#e74c3c",   # red
    "correct_color": "#3498db",  # blue
    "wrong_color":   "#e67e22",  # orange
    "neutral_color": "#95a5a6",  # grey
}


def _save(fig, path: Optional[str], dpi: int = 150):
    """Helper: save figure if path provided, then return fig."""
    if path:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"[Plot] Saved → {path}")
    return fig


def plot_confidence_histogram(
    confidences: np.ndarray,
    correct: np.ndarray,
    title: str = "Confidence Distribution",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Histogram of max softmax confidence, split by correct vs wrong predictions.

    A well-calibrated model should show:
      - Correct predictions clustered near 1.0
      - Wrong predictions spread toward lower confidence

    Args:
        confidences: Max probability per sample (N,)
        correct:     Boolean array, True if prediction correct (N,)
        title:       Plot title
        save_path:   If set, save figure here
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    bins = np.linspace(0, 1, 30)

    ax.hist(
        confidences[correct], bins=bins, alpha=0.6,
        color=STYLE["correct_color"], label=f"Correct (n={correct.sum():,})", density=True,
    )
    ax.hist(
        confidences[~correct], bins=bins, alpha=0.6,
        color=STYLE["wrong_color"], label=f"Wrong (n={(~correct).sum():,})", density=True,
    )

    ax.axvline(0.5, color="black", linestyle="--", alpha=0.5, label="0.5 threshold")
    ax.set_xlabel("Confidence (max softmax probability)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(0, 1)
    fig.tight_layout()

    return _save(fig, save_path)


def plot_uncertainty_vs_accuracy(
    uncertainty_scores: np.ndarray,
    correct: np.ndarray,
    method: str = "entropy",
    n_bins: int = 20,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bin samples by uncertainty and show accuracy per bin.

    Good uncertainty should show:
      - Low uncertainty bins → high accuracy
      - High uncertainty bins → low accuracy

    Args:
        uncertainty_scores: Per-sample uncertainty (N,)
        correct:            Boolean correctness array (N,)
        method:             Uncertainty method name (for axis label)
        n_bins:             Number of uncertainty bins
        save_path:          Save path
    """
    bin_edges  = np.linspace(uncertainty_scores.min(), uncertainty_scores.max(), n_bins + 1)
    bin_accs   = []
    bin_counts = []
    bin_centers = []

    for i in range(n_bins):
        mask = (uncertainty_scores >= bin_edges[i]) & (uncertainty_scores < bin_edges[i + 1])
        count = mask.sum()
        bin_counts.append(count)
        bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
        bin_accs.append(correct[mask].mean() if count > 0 else np.nan)

    bin_accs   = np.array(bin_accs)
    bin_counts = np.array(bin_counts)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Top: accuracy per uncertainty bin
    ax1.plot(bin_centers, bin_accs, "o-", color=STYLE["correct_color"], linewidth=2)
    ax1.axhline(correct.mean(), color="gray", linestyle="--", alpha=0.6, label=f"Overall acc = {correct.mean():.3f}")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"Accuracy vs {method.capitalize()} Uncertainty")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Bottom: sample counts per bin
    ax2.bar(bin_centers, bin_counts, width=(bin_edges[1] - bin_edges[0]) * 0.8,
            color=STYLE["neutral_color"], alpha=0.8)
    ax2.set_xlabel(f"{method.capitalize()} Score")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, save_path)


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history:   Dict with keys train_loss, val_loss, train_acc, val_acc
        save_path: Save path
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#3498db")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss",   color="#e74c3c")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], label="Train Acc", color="#3498db")
    ax2.plot(epochs, history["val_acc"],   label="Val Acc",   color="#e74c3c")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, save_path)
