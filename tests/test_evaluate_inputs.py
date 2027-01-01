"""Metrics must reject mismatched inputs and agree with the pairwise AUC."""
import random

import pytest

from gnn_fraud.evaluate import (best_threshold_f1, evaluate_all,
                                precision_recall_f1, roc_auc)


@pytest.mark.parametrize("metric", [precision_recall_f1, roc_auc, evaluate_all])
def test_mismatched_lengths_are_rejected(metric):
    with pytest.raises(ValueError, match="3 items but y_score has 2"):
        metric([1, 0, 1], [0.9, 0.1])


def test_auc_matches_the_pairwise_definition():
    rng = random.Random(0)
    for _ in range(50):
        y = [rng.randint(0, 1) for _ in range(40)]
        s = [rng.choice([0.1, 0.2, 0.3, 0.7, rng.random()]) for _ in y]
        pos = [v for t, v in zip(y, s) if t == 1]
        neg = [v for t, v in zip(y, s) if t == 0]
        if not pos or not neg:
            continue
        expected = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        assert roc_auc(y, s) == pytest.approx(expected / (len(pos) * len(neg)))


@pytest.mark.parametrize("metric", [precision_recall_f1, roc_auc, evaluate_all,
                                    best_threshold_f1])
def test_nan_scores_are_rejected(metric):
    with pytest.raises(ValueError, match="NaN"):
        metric([1, 0, 1, 0], [0.9, float("nan"), 0.4, 0.2])
