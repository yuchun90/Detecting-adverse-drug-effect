import pytest

from ade.metrics import classification_metrics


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
