"""
trainer.py
----------
Training loop for the CNN classifier.

Responsibilities:
  - One epoch of training (forward, loss, backward, optimizer step)
  - One epoch of validation (no gradients)
  - Orchestrate callbacks (early stopping, checkpointing)
  - Log metrics per epoch

Keeps zero knowledge of uncertainty — that's the uncertainty/ module's job.
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Optional, Dict
from tqdm import tqdm

from .callbacks import EarlyStopping, ModelCheckpoint


class Trainer:
    """
    Manages the full training lifecycle for the CNN.

    Args:
        model:          CNN model to train
        optimizer:      PyTorch optimizer
        scheduler:      LR scheduler (optional, called per epoch)
        device:         "cpu", "cuda", or "mps"
        callbacks:      List of EarlyStopping / ModelCheckpoint instances
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        device: str = "cpu",
        callbacks: Optional[List] = None,
    ):
        self.model     = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device    = torch.device(device)
        self.callbacks = callbacks or []
        self.criterion = nn.CrossEntropyLoss()

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 20,
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            train_loader: Training DataLoader
            val_loader:   Validation DataLoader
            epochs:       Maximum number of epochs

        Returns:
            history dict with loss/accuracy per epoch
        """
        print(f"\n{'='*55}")
        print(f"  Training on {self.device} for up to {epochs} epochs")
        print(f"{'='*55}\n")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            train_loss, train_acc = self._train_epoch(train_loader)
            val_loss, val_acc     = self._val_epoch(val_loader)

            elapsed = time.time() - t0

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            print(
                f"Epoch {epoch:>3}/{epochs} | "
                f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f} | "
                f"{elapsed:.1f}s"
            )

            # Step LR scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            # Run callbacks
            stop = False
            for cb in self.callbacks:
                if isinstance(cb, ModelCheckpoint):
                    cb.step(val_loss, self.model)
                elif isinstance(cb, EarlyStopping):
                    if cb.step(val_loss):
                        stop = True

            if stop:
                print(f"\n[Trainer] Early stopping at epoch {epoch}.")
                break

        print(f"\n[Trainer] Training complete.\n")
        return self.history

    def _train_epoch(self, loader: DataLoader):
        """One full pass through the training set."""
        self.model.train()
        total_loss  = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(loader, desc="  Train", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss   = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss    += loss.item() * images.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

        return total_loss / total_samples, total_correct / total_samples

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader):
        """One full pass through the validation set (no gradients)."""
        self.model.eval()
        total_loss    = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(loader, desc="  Val  ", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images)
            loss   = self.criterion(logits, labels)

            total_loss    += loss.item() * images.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

        return total_loss / total_samples, total_correct / total_samples

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """
        Run evaluation on any loader and return full metrics dict.

        Returns:
            dict with loss, accuracy, and per-class counts
        """
        self.model.eval()
        total_loss    = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images)
            loss   = self.criterion(logits, labels)

            total_loss    += loss.item() * images.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

        return {
            "loss":     total_loss / total_samples,
            "accuracy": total_correct / total_samples,
            "n":        total_samples,
        }
