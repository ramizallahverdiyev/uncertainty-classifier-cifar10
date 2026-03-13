"""
mc_estimator.py
---------------
High-level interface for Monte Carlo Dropout uncertainty estimation.

Runs N stochastic forward passes over a full DataLoader and collects:
  - mean predicted probabilities
  - variance across passes (epistemic uncertainty)
  - entropy of the mean prediction (aleatoric + epistemic uncertainty)

The distinction matters:
  - Entropy on mean probs   → total uncertainty (both types)
  - Variance across passes  → epistemic uncertainty (model doesn't know)

For this project we use both signals and let the selective classifier
decide which threshold to apply.
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import Dict

from models.mc_dropout import MCDropoutWrapper
from .entropy import compute_entropy, compute_normalized_entropy


class MCEstimator:
    """
    Runs MC Dropout inference over a full DataLoader.

    Args:
        model:     Trained CNN model
        n_samples: Number of stochastic forward passes per batch
        device:    torch device
    """

    def __init__(self, model: torch.nn.Module, n_samples: int = 50, device: str = "cpu"):
        self.mc_model = MCDropoutWrapper(model, n_samples=n_samples)
        self.n_samples = n_samples
        self.device = torch.device(device)
        self.mc_model.to(self.device)

    @torch.no_grad()
    def run(self, dataloader) -> Dict[str, np.ndarray]:
        """
        Run MC Dropout inference over the entire dataloader.

        Args:
            dataloader: PyTorch DataLoader (images, labels)

        Returns:
            dict with numpy arrays, one row per sample:
                labels:             True class labels (N,)
                predictions:        Predicted class (N,)
                mean_probs:         Mean softmax probs (N, num_classes)
                variance:           Per-class variance (N, num_classes)
                mean_variance:      Mean variance across classes (N,) — scalar uncertainty
                entropy:            Entropy of mean prediction (N,)
                normalized_entropy: Entropy in [0, 1] (N,)
                correct:            Boolean, prediction == label (N,)
        """
        all_labels         = []
        all_predictions    = []
        all_mean_probs     = []
        all_variance       = []
        all_mean_variance  = []
        all_entropy        = []
        all_norm_entropy   = []

        print(f"[MCEstimator] Running {self.n_samples} forward passes per batch...")

        for images, labels in tqdm(dataloader, desc="MC Inference"):
            images = images.to(self.device)

            # MCDropoutWrapper returns (mean_probs, variance)
            mean_probs, variance = self.mc_model(images)

            mean_variance      = variance.mean(dim=1)                        # (B,)
            entropy            = compute_entropy(mean_probs)                  # (B,)
            normalized_entropy = compute_normalized_entropy(mean_probs)       # (B,)
            predictions        = mean_probs.argmax(dim=1)                     # (B,)

            all_labels.append(labels.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())
            all_mean_probs.append(mean_probs.cpu().numpy())
            all_variance.append(variance.cpu().numpy())
            all_mean_variance.append(mean_variance.cpu().numpy())
            all_entropy.append(entropy.cpu().numpy())
            all_norm_entropy.append(normalized_entropy.cpu().numpy())

        labels_np      = np.concatenate(all_labels)
        predictions_np = np.concatenate(all_predictions)

        return {
            "labels":             labels_np,
            "predictions":        predictions_np,
            "mean_probs":         np.concatenate(all_mean_probs),
            "variance":           np.concatenate(all_variance),
            "mean_variance":      np.concatenate(all_mean_variance),
            "entropy":            np.concatenate(all_entropy),
            "normalized_entropy": np.concatenate(all_norm_entropy),
            "correct":            (labels_np == predictions_np),
        }

    @torch.no_grad()
    def run_single(self, image: torch.Tensor) -> dict:
        """
        Run MC Dropout on a single image and return a human-readable report.

        Args:
            image: Single image tensor (1, C, H, W) or (C, H, W)

        Returns:
            dict with prediction, confidence, uncertainty label, and decision
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)   # add batch dim

        image = image.to(self.device)
        result = self.mc_model.predict_with_uncertainty(image)

        prediction    = result["predictions"].item()
        mean_probs    = result["mean_probs"][0]
        mean_variance = result["mean_variance"][0].item()
        entropy       = compute_normalized_entropy(result["mean_probs"])[0].item()

        # Decision rule: reject if either entropy or variance is high
        is_uncertain = entropy > 0.5 or mean_variance > 0.01

        return {
            "prediction":        prediction,
            "confidence":        mean_probs[prediction].item(),
            "normalized_entropy": entropy,
            "mean_variance":     mean_variance,
            "uncertainty_level": "High" if is_uncertain else "Low",
            "decision":          "Reject prediction" if is_uncertain else "Accept prediction",
            "class_probs":       mean_probs.cpu().numpy(),
        }
