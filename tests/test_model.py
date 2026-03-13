"""
test_model.py
-------------
Tests for the ResNet-style CNN (CIFAR-10 version) and MC Dropout wrapper.
"""

import pytest
import torch
from models.cnn import CNN, ResidualBlock
from models.mc_dropout import MCDropoutWrapper


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def model():
    return CNN(input_channels=3, num_classes=10, dropout_rate=0.3, hidden_dim=512)


@pytest.fixture
def small_model():
    return CNN(input_channels=3, num_classes=5, dropout_rate=0.5, hidden_dim=128)


@pytest.fixture
def cifar_batch():
    """32x32 RGB batch — matches CIFAR-10 dimensions."""
    return torch.randn(8, 3, 32, 32)


# ── ResidualBlock tests ───────────────────────────────────────────────────────

def test_residual_block_same_dims():
    block = ResidualBlock(64, 64, stride=1)
    x = torch.randn(4, 64, 16, 16)
    out = block(x)
    assert out.shape == (4, 64, 16, 16)


def test_residual_block_downsample():
    block = ResidualBlock(64, 128, stride=2)
    x = torch.randn(4, 64, 16, 16)
    out = block(x)
    assert out.shape == (4, 128, 8, 8)


def test_residual_block_output_is_finite():
    block = ResidualBlock(64, 64)
    x = torch.randn(2, 64, 8, 8)
    out = block(x)
    assert torch.isfinite(out).all()


# ── CNN output shape ──────────────────────────────────────────────────────────

def test_output_shape_standard(model, cifar_batch):
    out = model(cifar_batch)
    assert out.shape == (8, 10)


def test_output_shape_small_model(small_model):
    x = torch.randn(4, 3, 32, 32)
    out = small_model(x)
    assert out.shape == (4, 5)


def test_output_is_logits_not_probs(model, cifar_batch):
    """Logits should not sum to 1."""
    out = model(cifar_batch)
    row_sums = out.sum(dim=1)
    assert not torch.allclose(row_sums, torch.ones(8), atol=0.01)


def test_predict_proba_sums_to_one(model, cifar_batch):
    model.eval()
    probs = model.predict_proba(cifar_batch)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones(8), atol=1e-5)


def test_predict_proba_in_range(model, cifar_batch):
    model.eval()
    probs = model.predict_proba(cifar_batch)
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_count_parameters(model):
    n = model.count_parameters()
    assert n > 100_000   # ResNet should be much larger than MNIST CNN


def test_output_finite(model, cifar_batch):
    out = model(cifar_batch)
    assert torch.isfinite(out).all()


# ── MC Dropout tests ──────────────────────────────────────────────────────────

def test_mc_dropout_shape(model, cifar_batch):
    wrapper = MCDropoutWrapper(model, n_samples=5)
    mean, var = wrapper.predict(cifar_batch)
    assert mean.shape == (8, 10)
    assert var.shape  == (8, 10)


def test_mc_dropout_produces_variance(model, cifar_batch):
    """Different stochastic passes should disagree — variance > 0."""
    wrapper = MCDropoutWrapper(model, n_samples=20)
    _, var = wrapper.predict(cifar_batch)
    assert var.mean().item() > 0.0


def test_mc_dropout_mean_is_proba(model, cifar_batch):
    """Mean of softmax passes should sum to ~1."""
    wrapper = MCDropoutWrapper(model, n_samples=10)
    mean, _ = wrapper.predict(cifar_batch)
    sums = mean.sum(dim=1)
    assert torch.allclose(sums, torch.ones(8), atol=1e-4)
