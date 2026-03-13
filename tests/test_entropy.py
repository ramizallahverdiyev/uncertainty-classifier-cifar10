"""
test_entropy.py
---------------
Unit tests for entropy and calibration computations.
"""

import pytest
import numpy as np
import torch
from uncertainty.entropy import (
    compute_entropy,
    compute_normalized_entropy,
    compute_max_prob,
    compute_uncertainty_softmax,
    logits_to_uncertainty,
)
from uncertainty.calibration import compute_ece, compute_reliability_data


# ── Entropy Tests ─────────────────────────────────────────────────────────────

def test_entropy_perfectly_certain():
    """One-hot distribution → entropy = 0."""
    probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    entropy = compute_entropy(probs)
    assert abs(entropy.item()) < 1e-4, f"Expected ~0, got {entropy.item()}"


def test_entropy_perfectly_uniform():
    """Uniform distribution → maximum entropy = log(num_classes)."""
    n = 10
    probs = torch.ones(1, n) / n
    entropy = compute_entropy(probs)
    expected = np.log(n)
    assert abs(entropy.item() - expected) < 1e-4, f"Expected {expected:.4f}, got {entropy.item():.4f}"


def test_normalized_entropy_range():
    """Normalized entropy should always be in [0, 1]."""
    # Test with various distributions
    test_cases = [
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),   # certain
        torch.tensor([[0.25, 0.25, 0.25, 0.25]]),  # uniform
        torch.tensor([[0.7, 0.1, 0.1, 0.1]]),   # skewed
        torch.tensor([[0.4, 0.35, 0.15, 0.1]]),  # mixed
    ]
    for probs in test_cases:
        ne = compute_normalized_entropy(probs)
        assert 0.0 <= ne.item() <= 1.0 + 1e-6, f"Normalized entropy out of range: {ne.item()}"


def test_normalized_entropy_one_hot_is_zero():
    """One-hot → normalized entropy = 0."""
    probs = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    ne = compute_normalized_entropy(probs)
    assert abs(ne.item()) < 1e-4


def test_normalized_entropy_uniform_is_one():
    """Uniform → normalized entropy = 1."""
    n = 10
    probs = torch.ones(1, n) / n
    ne = compute_normalized_entropy(probs)
    assert abs(ne.item() - 1.0) < 1e-4, f"Expected 1.0, got {ne.item()}"


def test_entropy_ordering():
    """More uniform distribution → higher entropy."""
    certain  = torch.tensor([[0.9, 0.05, 0.03, 0.02]])
    moderate = torch.tensor([[0.5, 0.3, 0.1, 0.1]])
    uniform  = torch.tensor([[0.25, 0.25, 0.25, 0.25]])

    e_certain  = compute_entropy(certain).item()
    e_moderate = compute_entropy(moderate).item()
    e_uniform  = compute_entropy(uniform).item()

    assert e_certain < e_moderate < e_uniform, \
        f"Entropy ordering wrong: {e_certain:.4f}, {e_moderate:.4f}, {e_uniform:.4f}"


def test_entropy_batch():
    """Entropy should work correctly on batches."""
    probs = torch.rand(32, 10)
    probs = probs / probs.sum(dim=1, keepdim=True)   # normalize
    entropy = compute_entropy(probs)
    assert entropy.shape == (32,)
    assert (entropy >= 0).all()


def test_max_prob():
    """Max prob should return the highest probability in each row."""
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.4, 0.4, 0.2]])
    mp = compute_max_prob(probs)
    assert abs(mp[0].item() - 0.7) < 1e-6
    assert abs(mp[1].item() - 0.4) < 1e-6


def test_compute_uncertainty_softmax_keys():
    """compute_uncertainty_softmax should return all expected keys."""
    probs = torch.rand(8, 10)
    probs = probs / probs.sum(dim=1, keepdim=True)
    result = compute_uncertainty_softmax(probs)

    expected = {"predictions", "max_prob", "entropy", "normalized_entropy"}
    assert expected.issubset(result.keys())


def test_logits_to_uncertainty_includes_probs():
    """logits_to_uncertainty should add 'probs' key."""
    logits = torch.randn(4, 10)
    result = logits_to_uncertainty(logits)
    assert "probs" in result
    sums = result["probs"].sum(dim=1)
    assert torch.allclose(sums, torch.ones(4), atol=1e-5)


# ── Calibration Tests ──────────────────────────────────────────────────────────

def test_ece_perfect_calibration():
    """
    Perfectly calibrated model: confidence = accuracy in each bin.
    ECE should be ~0.
    """
    np.random.seed(0)
    n = 1000
    # Assign confidences uniformly, then make accuracy match confidence exactly
    confidences = np.random.uniform(0, 1, n)
    correct = np.random.binomial(1, confidences).astype(bool)
    ece = compute_ece(confidences, correct, n_bins=10)
    # With enough samples this should be small (not exactly 0 due to randomness)
    assert ece < 0.1, f"ECE too high for approximately calibrated model: {ece:.4f}"


def test_ece_overconfident():
    """
    Overconfident model: always says 1.0 confidence but only 70% accurate.
    ECE should be ~0.30.
    """
    n = 1000
    confidences = np.ones(n)         # always says 100%
    correct = np.random.binomial(1, 0.7, n).astype(bool)
    ece = compute_ece(confidences, correct, n_bins=10)
    assert 0.25 < ece < 0.35, f"ECE for overconfident model should be ~0.30, got {ece:.4f}"


def test_reliability_data_bin_counts_sum():
    """Bin counts should sum to total number of samples."""
    np.random.seed(1)
    n = 500
    confidences = np.random.uniform(0.5, 1.0, n)
    correct = np.random.binomial(1, confidences).astype(bool)
    rel = compute_reliability_data(confidences, correct, n_bins=10)
    assert rel["bin_counts"].sum() == n, "Bin counts don't sum to total samples"


def test_reliability_data_accuracy_in_range():
    """All non-empty bin accuracies should be in [0, 1]."""
    np.random.seed(2)
    n = 300
    confidences = np.random.uniform(0, 1, n)
    correct = np.random.binomial(1, 0.8, n).astype(bool)
    rel = compute_reliability_data(confidences, correct, n_bins=10)

    for i, count in enumerate(rel["bin_counts"]):
        if count > 0:
            acc = rel["bin_accuracies"][i]
            assert 0.0 <= acc <= 1.0, f"Bin {i} accuracy out of range: {acc}"
