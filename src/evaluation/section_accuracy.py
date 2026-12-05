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


def section_precision(gold_labels: list[str], pred_labels: list[str]) -> dict[str, float]:
    """Return per-section routing precision over S, O, A and P.

    Precision for section k: among entity utterances, meaning gold label is not
    'none', that are predicted k, the fraction whose gold label is k. Utterances
    with gold 'none' are excluded whatever their prediction. A section that is
    never predicted on an entity utterance gets precision 0.0.
    """
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold and predicted label lists must be the same length")
    hits: dict[str, int] = {s: 0 for s in SOAP_SECTIONS}
    predicted: dict[str, int] = {s: 0 for s in SOAP_SECTIONS}
    for gold, pred in zip(gold_labels, pred_labels):
        if gold == "none" or pred not in SOAP_SECTIONS:
            continue
        predicted[pred] += 1
        if gold == pred:
            hits[pred] += 1
    return {
        section: (hits[section] / predicted[section] if predicted[section] else 0.0)
        for section in SOAP_SECTIONS
    }


def f1_score(precision: float, recall: float) -> float:
    """Return the harmonic mean of precision and recall, 0.0 when both are 0."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def routing_metrics(gold_labels: list[str], pred_labels: list[str]) -> dict:
    """Return per-section recall, precision and F1, macro F1 and overall accuracy.

    Recall is section_accuracy_by_section, precision is section_precision and
    macro F1 is the unweighted mean of the S, O, A and P F1 scores. Gold 'none'
    utterances are excluded throughout. Also returns the raw counts behind the
    rates: gold support and entity predictions per section.
    """
    by_section = section_accuracy_by_section(gold_labels, pred_labels)
    recall = {s: by_section[s] for s in SOAP_SECTIONS}
    precision = section_precision(gold_labels, pred_labels)
    f1 = {s: f1_score(precision[s], recall[s]) for s in SOAP_SECTIONS}
    entity_pairs = [(g, p) for g, p in zip(gold_labels, pred_labels) if g != "none"]
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "macro_f1": sum(f1.values()) / len(SOAP_SECTIONS),
        "overall_accuracy": by_section["overall"],
        "entities": len(entity_pairs),
        "gold_support": {s: sum(1 for g, _ in entity_pairs if g == s) for s in SOAP_SECTIONS},
        "predicted_count": {s: sum(1 for _, p in entity_pairs if p == s) for s in SOAP_SECTIONS},
        "correct": {s: sum(1 for g, p in entity_pairs if g == p == s) for s in SOAP_SECTIONS},
    }
