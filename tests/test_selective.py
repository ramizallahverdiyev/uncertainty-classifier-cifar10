"""
test_selective.py
-----------------
Unit tests for selective classification and evaluation metrics.
"""

import pytest
import numpy as np
from evaluation.selective import SelectiveClassifier, find_threshold_for_coverage
from evaluation.metrics import compute_all_metrics, coverage_accuracy_curve
from evaluation.ood import OODDetector


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_data():
    """
    200 samples: 160 correct (low uncertainty), 40 wrong (high uncertainty).
    Ideal case: uncertainty perfectly separates correct/wrong predictions.
    """
    np.random.seed(42)
    n = 200

    labels      = np.random.randint(0, 10, n)
    predictions = labels.copy()

    # Mark 40 as wrong
    wrong_idx = np.random.choice(n, 40, replace=False)
    predictions[wrong_idx] = (labels[wrong_idx] + 1) % 10

    # Low uncertainty for correct, high for wrong
    uncertainty = np.random.uniform(0.0, 0.2, n)
    uncertainty[wrong_idx] = np.random.uniform(0.6, 1.0, 40)

    return labels, predictions, uncertainty


@pytest.fixture
def selective(synthetic_data):
    labels, predictions, uncertainty = synthetic_data
    return SelectiveClassifier(uncertainty, predictions, labels, method="test")


# ── SelectiveClassifier Tests ──────────────────────────────────────────────────

def test_threshold_zero_accepts_nothing(selective):
    """Threshold=0 → reject all → coverage=0."""
    result = selective.apply_threshold(0.0)
    assert result["coverage"] == 0.0
    assert result["n_accepted"] == 0


def test_threshold_one_accepts_all(selective):
    """Threshold=1.0 → accept all uncertain samples in synthetic data."""
    result = selective.apply_threshold(1.0)
    assert result["coverage"] == 1.0
    assert result["n_accepted"] == 200


def test_coverage_increases_with_threshold(selective):
    """Higher threshold → more accepted → higher coverage."""
    thresholds = [0.0, 0.2, 0.5, 0.8, 1.0]
    coverages  = [selective.apply_threshold(t)["coverage"] for t in thresholds]
    for i in range(len(coverages) - 1):
        assert coverages[i] <= coverages[i + 1], \
            f"Coverage should be non-decreasing: {coverages}"


def test_selective_accuracy_higher_at_low_coverage(synthetic_data):
    """
    In our synthetic data, low threshold (reject uncertain) → high accuracy.
    High threshold (accept all) → lower accuracy (~0.80).
    """
    labels, predictions, uncertainty = synthetic_data
    sel = SelectiveClassifier(uncertainty, predictions, labels)

    low_cov  = sel.apply_threshold(0.2)   # Accept only confident ones
    high_cov = sel.apply_threshold(1.0)   # Accept everything

    assert low_cov["selective_accuracy"] >= high_cov["selective_accuracy"], \
        "Low coverage should have higher accuracy"


def test_evaluate_at_coverages_returns_correct_count(selective):
    """evaluate_at_coverages should return one result per target."""
    targets = [1.0, 0.9, 0.8, 0.7]
    results = selective.evaluate_at_coverages(targets)
    assert len(results) == len(targets)


def test_evaluate_at_coverages_approximate_targets(selective):
    """Coverage should be approximately at the target level."""
    targets = [0.9, 0.8, 0.7]
    results = selective.evaluate_at_coverages(targets)
    for r, target in zip(results, targets):
        assert abs(r["coverage"] - target) < 0.05, \
            f"Coverage {r['coverage']:.3f} too far from target {target}"


def test_sweep_thresholds_length(selective):
    """sweep_thresholds should return exactly n_points results."""
    results = selective.sweep_thresholds(n_points=50)
    assert len(results) == 50


def test_find_threshold_for_full_coverage():
    """find_threshold_for_coverage at 1.0 should accept everything."""
    uncertainty = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    threshold = find_threshold_for_coverage(uncertainty, target_coverage=1.0)
    accepted = (uncertainty < threshold).sum()
    assert accepted == len(uncertainty), f"Expected all accepted, got {accepted}"


# ── Metrics Tests ─────────────────────────────────────────────────────────────

def test_compute_all_metrics_keys(synthetic_data):
    """compute_all_metrics should return all expected keys."""
    labels, predictions, uncertainty = synthetic_data
    confidences = 1.0 - uncertainty
    metrics = compute_all_metrics(labels, predictions, uncertainty, confidences)

    expected = {
        "accuracy", "precision_macro", "recall_macro", "f1_macro",
        "auroc_uncertainty", "n_total", "n_correct", "n_wrong",
        "mean_uncertainty_correct", "mean_uncertainty_wrong",
    }
    assert expected.issubset(metrics.keys()), f"Missing: {expected - metrics.keys()}"


def test_compute_all_metrics_n_total(synthetic_data):
    """n_correct + n_wrong should equal n_total."""
    labels, predictions, uncertainty = synthetic_data
    confidences = 1.0 - uncertainty
    metrics = compute_all_metrics(labels, predictions, uncertainty, confidences)
    assert metrics["n_correct"] + metrics["n_wrong"] == metrics["n_total"]


def test_auroc_separable_uncertainty(synthetic_data):
    """
    With uncertainty that perfectly separates correct/wrong,
    AUROC should be high (>0.8).
    """
    labels, predictions, uncertainty = synthetic_data
    confidences = 1.0 - uncertainty
    metrics = compute_all_metrics(labels, predictions, uncertainty, confidences)
    assert metrics["auroc_uncertainty"] > 0.8, \
        f"AUROC should be high with separable uncertainty: {metrics['auroc_uncertainty']:.4f}"


def test_coverage_accuracy_curve_shape(synthetic_data):
    """coverage_accuracy_curve should return arrays of n_points length."""
    labels, predictions, uncertainty = synthetic_data
    curve = coverage_accuracy_curve(labels, predictions, uncertainty, n_points=50)
    assert len(curve["coverage"]) == 50
    assert len(curve["selective_accuracy"]) == 50


def test_coverage_accuracy_curve_monotone(synthetic_data):
    """Coverage should be monotonically non-decreasing with threshold."""
    labels, predictions, uncertainty = synthetic_data
    curve = coverage_accuracy_curve(labels, predictions, uncertainty, n_points=100)
    cov = curve["coverage"]
    for i in range(len(cov) - 1):
        assert cov[i] <= cov[i + 1] + 1e-9, "Coverage not monotone"


# ── OOD Detector Tests ────────────────────────────────────────────────────────

def test_ood_detector_auroc_separable():
    """
    OOD data has much higher uncertainty → AUROC should be high.
    """
    np.random.seed(0)
    in_dist = np.random.uniform(0.0, 0.3, 500)   # low uncertainty
    ood     = np.random.uniform(0.7, 1.0, 500)   # high uncertainty

    detector = OODDetector(in_dist, ood, method="test")
    auroc = detector.compute_auroc()
    assert auroc > 0.9, f"AUROC should be >0.9 for separable OOD: {auroc:.4f}"


def test_ood_detector_auroc_random():
    """When in-dist and OOD have identical uncertainty, AUROC ≈ 0.5."""
    np.random.seed(1)
    in_dist = np.random.uniform(0, 1, 500)
    ood     = np.random.uniform(0, 1, 500)

    detector = OODDetector(in_dist, ood, method="test")
    auroc = detector.compute_auroc()
    assert 0.4 < auroc < 0.6, f"AUROC should be ~0.5 for random OOD: {auroc:.4f}"


def test_ood_summary_keys():
    """summary() should contain all expected keys."""
    in_dist  = np.random.uniform(0, 0.3, 100)
    ood      = np.random.uniform(0.7, 1.0, 100)
    detector = OODDetector(in_dist, ood)
    s = detector.summary()

    expected = {
        "auroc", "mean_uncertainty_in_dist", "mean_uncertainty_ood",
        "std_uncertainty_in_dist", "std_uncertainty_ood",
        "n_in_dist", "n_ood", "separation",
    }
    assert expected.issubset(s.keys())


def test_ood_separation_positive_when_ood_higher():
    """Separation should be positive when OOD has higher uncertainty."""
    in_dist  = np.array([0.1, 0.2, 0.15])
    ood      = np.array([0.8, 0.9, 0.85])
    detector = OODDetector(in_dist, ood)
    assert detector.summary()["separation"] > 0
