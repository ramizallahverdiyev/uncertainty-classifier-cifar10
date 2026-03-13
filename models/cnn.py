"""
cnn.py
------
ResNet-style CNN for CIFAR-10 classification.

Replaces the lightweight MNIST model with a deeper architecture
suitable for 32x32 RGB images. Uses residual connections to allow
stable training at greater depth.

Key design principle preserved from MNIST version:
  Dropout layers are ALWAYS present in the architecture.
  MCDropoutWrapper will activate them during inference for
  uncertainty estimation without modifying this file.

Architecture:
  Stem → ResBlock x2 (64) → ResBlock x2 (128) → ResBlock x2 (256)
  → GlobalAvgPool → Dropout → FC(512) → Dropout → FC(num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Basic residual block with two 3x3 convolutions and a skip connection.
    Optionally downsamples spatial dimensions with stride=2.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2   = nn.BatchNorm2d(out_channels)

        # Skip connection: project if dimensions change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CNN(nn.Module):
    """
    ResNet-style CNN designed for CIFAR-10 (32x32 RGB, 10 classes).

    Deeper and wider than the MNIST model to handle the increased
    complexity of natural image classification.

    Args:
        input_channels: Number of input channels (3 for RGB)
        num_classes:    Number of output classes (10 for CIFAR-10)
        dropout_rate:   Dropout probability for MC Dropout inference
        hidden_dim:     Size of the FC hidden layer
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        hidden_dim: int = 512,
    ):
        super().__init__()

        self.dropout_rate = dropout_rate
        self.num_classes  = num_classes

        # Stem: initial feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Residual stages — progressively deeper and wider
        # Each stage doubles channels, second block halves spatial dims
        self.layer1 = nn.Sequential(
            ResidualBlock(64,  64),
            ResidualBlock(64,  64),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(64,  128, stride=2),   # 32x32 → 16x16
            ResidualBlock(128, 128),
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),   # 16x16 → 8x8
            ResidualBlock(256, 256),
        )

        # Dropout after spatial pooling — main dropout for MC inference
        self.dropout1 = nn.Dropout(p=dropout_rate)

        # Classifier head
        self.fc1     = nn.Linear(256, hidden_dim)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        self.fc2     = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Logits of shape (B, num_classes).
            NOTE: Returns raw logits — apply softmax externally when needed.
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # Global average pooling: collapse spatial dims to 1x1
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)        # (B, 256)

        x = self.dropout1(x)             # MC Dropout point 1
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)             # MC Dropout point 2
        x = self.fc2(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns class probabilities via softmax."""
        return F.softmax(self.forward(x), dim=1)

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
