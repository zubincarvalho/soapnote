"""Tests for ROUGE-L and section-accuracy metrics.

BERTScore is not exercised here because it requires a model download.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.rouge import rouge_l, rouge_l_by_section
from src.evaluation.section_accuracy import (
    section_accuracy,
    section_accuracy_by_section,
)


def test_rouge_l_identical_is_one():
    assert rouge_l(["the cat sat"], ["the cat sat"]) == 1.0


def test_rouge_l_disjoint_is_low():
    assert rouge_l(["alpha beta"], ["gamma delta"]) < 0.2


def test_rouge_l_by_section_skips_empty_refs():
    preds = [{"S": "cough and fever", "O": "", "A": "", "P": ""}]
    refs = [{"S": "cough and fever", "O": "", "A": "", "P": ""}]
    result = rouge_l_by_section(preds, refs)
    assert result["S"] == 1.0
    assert result["O"] == 0.0  # no reference -> not counted, defaults to 0
    assert result["overall"] == 1.0


def test_section_accuracy_excludes_none():
    gold = ["S", "O", "none", "P"]
    pred = ["S", "A", "S", "P"]
    # entities: S,O,P -> correct S and P -> 2/3
    assert abs(section_accuracy(gold, pred) - 2 / 3) < 1e-9


def test_section_accuracy_by_section():
    gold = ["S", "S", "O", "A", "P"]
    pred = ["S", "O", "O", "P", "P"]
    acc = section_accuracy_by_section(gold, pred)
    assert acc["S"] == 0.5
    assert acc["O"] == 1.0
    assert acc["A"] == 0.0
    assert acc["P"] == 1.0
    assert "overall" in acc
