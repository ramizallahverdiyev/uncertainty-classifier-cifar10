"""
reliability.py
--------------
Reliability diagram (calibration plot).

A reliability diagram shows:
  X-axis: mean predicted confidence in each bin
  Y-axis: fraction of correct predictions in each bin

Perfect calibration = points fall on the diagonal (y = x line).
Overconfident model = points fall below the diagonal.
Underconfident model = points fall above the diagonal.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

from uncertainty.calibration import compute_reliability_data, compute_ece


def plot_reliability_diagram(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
    title: str = "Reliability Diagram",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot reliability diagram with gap shading.

    Args:
        confidences: Max predicted probability per sample (N,)
        correct:     Boolean correctness per sample (N,)
        n_bins:      Number of confidence bins
        title:       Plot title
        save_path:   Save path

    Returns:
        matplotlib Figure
    """
    rel = compute_reliability_data(confidences, correct, n_bins)
    ece = compute_ece(confidences, correct, n_bins)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration", alpha=0.6)

    # Gap shading — red = overconfident, blue = underconfident
    for i in range(n_bins):
        conf = rel["bin_confidences"][i]
        acc  = rel["bin_accuracies"][i]
        if rel["bin_counts"][i] == 0:
            continue

        color = "#e74c3c" if conf > acc else "#3498db"
        ax.bar(
            conf,
            abs(conf - acc),
            width=1.0 / n_bins * 0.9,
            bottom=min(conf, acc),
            color=color,
            alpha=0.3,
        )

    # Actual calibration line
    mask = rel["bin_counts"] > 0
    ax.plot(
        rel["bin_confidences"][mask],
        rel["bin_accuracies"][mask],
        "o-",
        color="#2c3e50",
        linewidth=2,
        markersize=6,
        label=f"Model (ECE = {ece:.3f})",
    )

    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # ECE annotation
    ax.text(
        0.98, 0.02,
        f"ECE = {ece:.4f}",
        ha="right", va="bottom",
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
    )

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")

    return fig
