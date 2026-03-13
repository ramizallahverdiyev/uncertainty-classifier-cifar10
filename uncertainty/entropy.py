"""
entropy.py
----------
Softmax-based uncertainty estimation.

Two signals extracted from a single forward pass:
  1. Max probability  — how confident is the top prediction?
  2. Prediction entropy — how spread out is the distribution?

Entropy formula:
    H(p) = -sum(p_i * log(p_i))

Entropy range:
    Min = 0.0  → model is perfectly certain (one class gets prob=1.0)
    Max = log(num_classes) → model is completely uniform (pure guessing)

We normalize entropy to [0, 1] by dividing by log(num_classes).
This makes thresholds interpretable regardless of number of classes.
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def compute_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Shannon entropy for each sample in the batch.

    Args:
        probs: Softmax probabilities (B, num_classes). Must sum to 1.
        eps:   Small value to avoid log(0)

    Returns:
        entropy: Raw entropy per sample (B,), in nats
    """
    # Clamp to avoid log(0) numerical issues
    probs = probs.clamp(min=eps)
    entropy = -(probs * torch.log(probs)).sum(dim=1)   # (B,)
    return entropy


def compute_normalized_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute entropy normalized to [0, 1].

    Divides raw entropy by log(num_classes) — the theoretical maximum.
    0.0 = perfectly certain, 1.0 = completely uncertain (uniform distribution).

    Args:
        probs: Softmax probabilities (B, num_classes)
        eps:   Numerical stability constant

    Returns:
        normalized_entropy: (B,) values in [0, 1]
    """
    num_classes = probs.shape[1]
    raw_entropy = compute_entropy(probs, eps)
    max_entropy = torch.log(torch.tensor(float(num_classes)))
    return raw_entropy / max_entropy


def compute_max_prob(probs: torch.Tensor) -> torch.Tensor:
    """
    Extract the maximum predicted probability per sample.

    This is the simplest confidence signal: just how confident
    is the model in its top prediction?

    Args:
        probs: Softmax probabilities (B, num_classes)

    Returns:
        max_probs: (B,) — confidence score per sample, in [0, 1]
    """
    return probs.max(dim=1).values


def compute_uncertainty_softmax(probs: torch.Tensor) -> dict:
    """
    Full softmax uncertainty report for a batch.

    Single entry point that returns everything downstream modules need.

    Args:
        probs: Softmax probabilities (B, num_classes)

    Returns:
        dict with:
            predictions:         Predicted class indices (B,)
            max_prob:            Max probability per sample (B,)
            entropy:             Raw entropy per sample (B,)
            normalized_entropy:  Entropy in [0,1] per sample (B,)
            is_uncertain:        Boolean mask, True = uncertain (B,)
                                 (based on normalized entropy > 0.5)
    """
    predictions        = probs.argmax(dim=1)
    max_prob           = compute_max_prob(probs)
    entropy            = compute_entropy(probs)
    normalized_entropy = compute_normalized_entropy(probs)

    return {
        "predictions":        predictions,
        "max_prob":           max_prob,
        "entropy":            entropy,
        "normalized_entropy": normalized_entropy,
    }


def logits_to_uncertainty(logits: torch.Tensor) -> dict:
    """
    Convenience wrapper: converts raw logits → probabilities → uncertainty report.

    Args:
        logits: Raw model output (B, num_classes)

    Returns:
        Same dict as compute_uncertainty_softmax, plus "probs" key
    """
    probs = F.softmax(logits, dim=1)
    result = compute_uncertainty_softmax(probs)
    result["probs"] = probs
    return result
