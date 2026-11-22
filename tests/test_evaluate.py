import numpy as np
from sklearn.metrics import f1_score

from hatespeech.config import LABELS
from hatespeech.evaluate import (
    aggregate_metrics,
    bootstrap_ci,
    per_class_report,
    tune_thresholds,
)


def _separable_case(n: int = 300, seed: int = 0):
    """Positivos recebem probabilidade em [0,6; 1] e negativos em [0; 0,4]."""
    rng = np.random.default_rng(seed)
    y_true = (rng.random((n, len(LABELS))) < 0.3).astype(np.float32)
    noise = rng.random((n, len(LABELS))) * 0.4
    y_prob = np.where(y_true == 1, 0.6 + noise, noise).astype(np.float32)
    return y_true, y_prob


def test_tune_thresholds_finds_a_separating_threshold():
    y_true, y_prob = _separable_case()
    thresholds = tune_thresholds(y_true, y_prob)
    assert thresholds.shape == (len(LABELS),)
    for j in range(len(LABELS)):
        assert 0.39 < thresholds[j] <= 0.6
        pred = (y_prob[:, j] >= thresholds[j]).astype(int)
        assert f1_score(y_true[:, j], pred) == 1.0


def test_tune_thresholds_keeps_default_without_positives():
    y_true, y_prob = _separable_case()
    y_true[:, 3] = 0
    assert tune_thresholds(y_true, y_prob)[3] == 0.5


def test_aggregate_metrics_on_perfect_prediction():
    y_true, y_prob = _separable_case()
    metrics = aggregate_metrics(y_true, y_prob, np.full(len(LABELS), 0.5))
    assert metrics["f1_macro"] == metrics["f1_micro"] == metrics["f1_weighted"] == 1.0
    assert metrics["roc_auc_macro"] == metrics["pr_auc_macro"] == 1.0
    assert metrics["subset_accuracy"] == 1.0
    assert metrics["hamming_loss"] == 0.0


def test_aggregate_metrics_skips_labels_without_positives_in_auc():
    y_true, y_prob = _separable_case()
    y_true[:, 0] = 0
    metrics = aggregate_metrics(y_true, y_prob, np.full(len(LABELS), 0.5))
    assert np.isfinite(metrics["roc_auc_macro"]) and np.isfinite(metrics["pr_auc_macro"])


def test_per_class_report_schema():
    y_true, y_prob = _separable_case()
    report = per_class_report(y_true, y_prob, np.full(len(LABELS), 0.5))
    assert list(report.columns) == [
        "categoria", "limiar", "suporte", "precisao", "recall", "f1", "roc_auc", "pr_auc",
    ]
    assert report["suporte"].tolist() == y_true.sum(axis=0).astype(int).tolist()
    assert (report["f1"] == 1.0).all()


def test_bootstrap_ci_is_deterministic_and_well_formed():
    y_true, y_prob = _separable_case()
    y_prob = np.clip(y_prob + np.random.default_rng(1).normal(0, 0.3, y_prob.shape), 0, 1)
    thresholds = np.full(len(LABELS), 0.5)
    first = bootstrap_ci(y_true, y_prob, thresholds, n_boot=200)
    second = bootstrap_ci(y_true, y_prob, thresholds, n_boot=200)
    assert first.equals(second)
    assert (first["ic95_inf"] <= first["ic95_sup"]).all()
    assert list(first.columns) == [
        "categoria", "suporte_teste", "f1", "ic95_inf", "ic95_sup", "largura_ic",
    ]
