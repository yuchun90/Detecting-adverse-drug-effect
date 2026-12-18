import numpy as np
import pytest

from ade.metrics import (
    best_f1_threshold,
    bootstrap_ci,
    classification_metrics,
    paired_bootstrap,
    threshold_for_recall,
)


def test_known_confusion_matrix():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0]
    m = classification_metrics(y_true, y_pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["specificity"] == pytest.approx(0.75)


def test_no_positive_predictions_gives_zero_not_nan():
    m = classification_metrics([1, 0], [0, 0])
    assert m["precision"] == 0.0
    assert m["f1"] == 0.0


def test_bootstrap_ci_contains_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    pred = np.where(rng.random(400) < 0.85, y, 1 - y)
    groups = np.repeat(np.arange(100), 4)
    ci = bootstrap_ci(y, pred, groups, reps=300, seed=0)
    f1 = classification_metrics(y, pred)["f1"]
    assert ci["f1"][0] <= f1 <= ci["f1"][1]
    assert ci == bootstrap_ci(y, pred, groups, reps=300, seed=0)


def test_correlated_groups_give_a_wider_interval():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 100)
    pred = np.where(rng.random(100) < 0.8, y, 1 - y)
    y4, pred4 = np.repeat(y, 4), np.repeat(pred, 4)  # copy each sentence 4 times

    clustered = bootstrap_ci(y4, pred4, np.repeat(np.arange(100), 4), reps=500, seed=0)
    naive = bootstrap_ci(y4, pred4, np.arange(400), reps=500, seed=0)

    width = lambda ci: ci["f1"][1] - ci["f1"][0]  # noqa: E731
    assert width(clustered) > 1.5 * width(naive)


def test_val_tuned_threshold_is_at_least_as_good_as_default():
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.1, 0.2, 0.35, 0.3, 0.8, 0.9])
    t = best_f1_threshold(y, prob)
    f1 = lambda th: classification_metrics(y, (prob >= th).astype(int))["f1"]  # noqa: E731
    assert f1(t) >= f1(0.5)


GROUPS = np.repeat(np.arange(10), 2)  # 10 papers, 2 sentences each
Y = np.array([1, 0] * 10)  # one positive and one negative per paper


def test_paired_bootstrap_identical_models_have_zero_difference():
    r = paired_bootstrap(Y, Y, Y, GROUPS, reps=50)
    assert r["diff"] == 0
    assert r["ci"] == [0.0, 0.0]


def test_paired_bootstrap_detects_a_clearly_better_model():
    worse = Y.copy()
    worse[::2] = 0  # misses the positive sentence in every paper
    r = paired_bootstrap(Y, Y, worse, GROUPS, reps=200)
    assert r["diff"] > 0
    assert r["ci"][0] > 0  # the whole interval is right of 0
    assert r["share_a_better"] == 1.0


def test_paired_bootstrap_is_antisymmetric():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, size=len(Y))
    b = rng.integers(0, 2, size=len(Y))
    ab = paired_bootstrap(Y, a, b, GROUPS, reps=100)
    ba = paired_bootstrap(Y, b, a, GROUPS, reps=100)
    assert ab["diff"] == pytest.approx(-ba["diff"])
    assert ab["ci"] == pytest.approx([-ba["ci"][1], -ba["ci"][0]])


@pytest.mark.parametrize("target, expected", [(0.5, 0.8), (0.75, 0.6), (1.0, 0.3)])
def test_threshold_for_recall_picks_the_strictest_threshold(target, expected):
    y = [1, 1, 1, 1, 0, 0]
    prob = [0.9, 0.8, 0.6, 0.3, 0.7, 0.1]
    assert threshold_for_recall(y, prob, target) == expected
