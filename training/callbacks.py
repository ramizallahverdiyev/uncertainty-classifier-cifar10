"""
callbacks.py
------------
Training callbacks: early stopping and model checkpointing.

Callbacks are stateful objects passed to the Trainer.
They hook into the end of each epoch and signal the Trainer to stop or save.
"""

import os
import torch
import numpy as np


class EarlyStopping:
    """
    Stop training when validation loss stops improving.

    Args:
        patience:  Number of epochs to wait after last improvement
        min_delta: Minimum change to count as improvement
        mode:      "min" (for loss) or "max" (for accuracy)
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, mode: str = "min"):
        self.patience  = patience
        self.min_delta = min_delta
        self.mode      = mode

        self.best_value   = np.inf if mode == "min" else -np.inf
        self.counter      = 0
        self.should_stop  = False

    def step(self, value: float) -> bool:
        """
        Call at the end of each epoch.

        Args:
            value: Metric to monitor (e.g., val_loss)

        Returns:
            True if training should stop
        """
        improved = (
            value < self.best_value - self.min_delta
            if self.mode == "min"
            else value > self.best_value + self.min_delta
        )

        if improved:
            self.best_value  = value
            self.counter     = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True
            print(f"[EarlyStopping] No improvement for {self.patience} epochs. Stopping.")

        return self.should_stop

    def reset(self):
        self.best_value  = np.inf if self.mode == "min" else -np.inf
        self.counter     = 0
        self.should_stop = False


class ModelCheckpoint:
    """
    Save the best model weights during training.

    Args:
        checkpoint_dir: Directory to save .pth files
        filename:       Name for the saved checkpoint
        monitor:        Metric name to watch (for logging only)
        mode:           "min" or "max"
    """

    def __init__(
        self,
        checkpoint_dir: str = "./outputs/checkpoints",
        filename: str = "best_model.pth",
        monitor: str = "val_loss",
        mode: str = "min",
    ):
        self.checkpoint_dir = checkpoint_dir
        self.filepath       = os.path.join(checkpoint_dir, filename)
        self.monitor        = monitor
        self.mode           = mode
        self.best_value     = np.inf if mode == "min" else -np.inf

        os.makedirs(checkpoint_dir, exist_ok=True)

    def step(self, value: float, model: torch.nn.Module) -> bool:
        """
        Save model if this is the best epoch so far.

        Args:
            value: Monitored metric value
            model: Model to save

        Returns:
            True if a new best was found and model was saved
        """
        improved = (
            value < self.best_value
            if self.mode == "min"
            else value > self.best_value
        )

        if improved:
            self.best_value = value
            torch.save(model.state_dict(), self.filepath)
            print(f"[Checkpoint] Saved best model → {self.filepath}  ({self.monitor}: {value:.4f})")
            return True

        return False

    def load_best(self, model: torch.nn.Module, device: str = "cpu") -> torch.nn.Module:
        """Load the best saved weights into the model."""
        state_dict = torch.load(self.filepath, map_location=device)
        model.load_state_dict(state_dict)
        print(f"[Checkpoint] Loaded best model from {self.filepath}")
        return model
