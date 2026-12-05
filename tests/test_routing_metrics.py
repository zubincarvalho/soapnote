"""Tests for per-section precision, F1 and macro F1 on routing labels."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.section_accuracy import f1_score, routing_metrics, section_precision

# Hand-computed example. Entities are the first seven positions.
# Gold S at 0,1,2; O at 3,4; A at 5; P at 6. Positions 7 and 8 are gold 'none',
# so their predictions, including the only A prediction, must be ignored.
GOLD = ["S", "S", "S", "O", "O", "A", "P", "none", "none"]
PRED = ["S", "S", "O", "O", "S", "S", "P", "A", "S"]


def test_precision_hand_computed():
    prec = section_precision(GOLD, PRED)
    # S predicted at 0,1,4,5, correct at 0,1 -> 2/4
    assert prec["S"] == pytest.approx(1 / 2)
    # O predicted at 2,3, correct at 3 -> 1/2
    assert prec["O"] == pytest.approx(1 / 2)
    # A is never predicted on an entity utterance -> 0, no error
    assert prec["A"] == 0.0
    # P predicted at 6, correct -> 1
    assert prec["P"] == 1.0


def test_routing_metrics_hand_computed():
    m = routing_metrics(GOLD, PRED)
    assert m["recall"] == pytest.approx({"S": 2 / 3, "O": 1 / 2, "A": 0.0, "P": 1.0})
    # S F1 = 2 * 1/2 * 2/3 / (1/2 + 2/3) = 4/7
    assert m["f1"] == pytest.approx({"S": 4 / 7, "O": 1 / 2, "A": 0.0, "P": 1.0})
    # (4/7 + 1/2 + 0 + 1) / 4 = 29/56
    assert m["macro_f1"] == pytest.approx(29 / 56)
    # correct at 0,1,3,6 out of 7 entities
    assert m["overall_accuracy"] == pytest.approx(4 / 7)
    assert m["entities"] == 7
    assert m["gold_support"] == {"S": 3, "O": 2, "A": 1, "P": 1}
    assert m["predicted_count"] == {"S": 4, "O": 2, "A": 0, "P": 1}
    assert m["correct"] == {"S": 2, "O": 1, "A": 0, "P": 1}


def test_section_never_predicted_anywhere():
    gold = ["S", "O", "none"]
    pred = ["S", "S", "S"]
    prec = section_precision(gold, pred)
    assert prec == {"S": 0.5, "O": 0.0, "A": 0.0, "P": 0.0}
    m = routing_metrics(gold, pred)
    assert m["f1"]["O"] == 0.0
    assert m["f1"]["A"] == 0.0


def test_pred_none_on_entity_hurts_recall_not_precision():
    gold = ["S", "S"]
    pred = ["S", "none"]
    m = routing_metrics(gold, pred)
    assert m["recall"]["S"] == 0.5
    assert m["precision"]["S"] == 1.0


def test_f1_zero_when_both_zero():
    assert f1_score(0.0, 0.0) == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        section_precision(["S"], ["S", "O"])
