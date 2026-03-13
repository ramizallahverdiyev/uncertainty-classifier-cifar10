"""
mc_dropout.py
-------------
Monte Carlo Dropout wrapper.

The key trick: call model.train() to keep dropout ACTIVE during inference,
then run N forward passes. The variance across passes quantifies uncertainty.

This wrapper doesn't modify the CNN — it just controls inference behavior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MCDropoutWrapper(nn.Module):
    """
    Wraps any model to perform Monte Carlo Dropout inference.

    Usage:
        model = CNN(...)
        mc_model = MCDropoutWrapper(model, n_samples=50)
        mean_probs, variance = mc_model(x)

    Args:
        model:     Trained CNN (or any model with dropout layers)
        n_samples: Number of stochastic forward passes per input
    """

    def __init__(self, model: nn.Module, n_samples: int = 50):
        super().__init__()
        self.model = model
        self.n_samples = n_samples

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run N stochastic forward passes with dropout enabled.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            mean_probs: Mean predicted probabilities (B, num_classes)
            variance:   Variance across passes (B, num_classes)
                        High variance = high uncertainty
        """
        # Enable dropout even in eval mode — this is the MC Dropout trick
        self._enable_dropout()

        all_probs = []  # will be list of (B, num_classes) tensors

        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = self.model(x)
                probs = F.softmax(logits, dim=1)   # (B, num_classes)
                all_probs.append(probs.unsqueeze(0))  # (1, B, num_classes)

        # Stack → (n_samples, B, num_classes)
        all_probs = torch.cat(all_probs, dim=0)

        mean_probs = all_probs.mean(dim=0)    # (B, num_classes)
        variance   = all_probs.var(dim=0)     # (B, num_classes)

        return mean_probs, variance

    def predict_with_uncertainty(self, x: torch.Tensor) -> dict:
        """
        Full uncertainty report for a batch.

        Returns a dict with:
            predictions:    Argmax class indices (B,)
            mean_probs:     Mean softmax probs (B, num_classes)
            variance:       Per-class variance (B, num_classes)
            mean_variance:  Scalar uncertainty per sample (B,) — mean across classes
            all_samples:    Raw stacked probs (n_samples, B, num_classes)
        """
        self._enable_dropout()

        all_probs = []
        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = self.model(x)
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.unsqueeze(0))

        all_probs = torch.cat(all_probs, dim=0)   # (n_samples, B, num_classes)

        mean_probs    = all_probs.mean(dim=0)      # (B, num_classes)
        variance      = all_probs.var(dim=0)       # (B, num_classes)
        mean_variance = variance.mean(dim=1)       # (B,) — scalar per sample
        predictions   = mean_probs.argmax(dim=1)   # (B,)

        return {
            "predictions":   predictions,
            "mean_probs":    mean_probs,
            "variance":      variance,
            "mean_variance": mean_variance,
            "all_samples":   all_probs,
        }

    def _enable_dropout(self):
        """
        Set the full model to eval mode (disables BatchNorm updates etc.),
        but re-enable only the Dropout layers.

        This is the canonical MC Dropout inference pattern.
        """
        self.model.eval()
        for module in self.model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()   # dropout ON
    def predict(self, x):
        """Run N stochastic forward passes and return (mean, var) over softmax probabilities."""
        self.train()  # activate dropout
        with torch.no_grad():
            passes = torch.stack([
                torch.softmax(self.model(x), dim=-1)
                for _ in range(self.n_samples)
            ])  # shape: (n_samples, batch, classes)
        mean = passes.mean(dim=0)
        var  = passes.var(dim=0)
        return mean, var
