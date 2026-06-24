"""Section-level routing accuracy: fraction of clinical entities placed in the
correct SOAP section relative to the reference.

Entities here are utterances carrying a non-'none' gold label. Accuracy is the
fraction of those whose predicted label matches the gold label. Filler turns
(gold 'none') are excluded from the denominator.
"""

from __future__ import annotations

from src.config import SOAP_SECTIONS


def section_accuracy(gold_labels: list[str], pred_labels: list[str]) -> float:
    """Return routing accuracy over entity utterances (gold label != 'none')."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold and predicted label lists must be the same length")
    correct = 0
    total = 0
    for gold, pred in zip(gold_labels, pred_labels):
        if gold == "none":
            continue
        total += 1
        if gold == pred:
            correct += 1
    return correct / total if total else 0.0


def section_accuracy_by_section(
    gold_labels: list[str], pred_labels: list[str]
) -> dict[str, float]:
    """Return per-section routing accuracy plus 'overall'.

    Per-section accuracy is recall: of entities whose gold section is k, the
    fraction predicted as k. The Assessment section is expected to be weakest.
    """
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold and predicted label lists must be the same length")
    sums: dict[str, int] = {s: 0 for s in SOAP_SECTIONS}
    counts: dict[str, int] = {s: 0 for s in SOAP_SECTIONS}
    for gold, pred in zip(gold_labels, pred_labels):
        if gold not in SOAP_SECTIONS:
            continue
        counts[gold] += 1
        if gold == pred:
            sums[gold] += 1
    result = {
        section: (sums[section] / counts[section] if counts[section] else 0.0)
        for section in SOAP_SECTIONS
    }
    result["overall"] = section_accuracy(gold_labels, pred_labels)
    return result
