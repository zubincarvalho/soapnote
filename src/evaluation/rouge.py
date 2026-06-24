"""ROUGE-L scoring (LCS-based F1, beta=1) over predictions and references.

Primary metric for comparison to MEDIQA-Chat 2023 baselines.
"""

from __future__ import annotations

from src.config import SOAP_SECTIONS


def _scorer():
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(predictions: list[str], references: list[str]) -> float:
    """Return mean ROUGE-L F1 over aligned prediction/reference pairs."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    if not predictions:
        return 0.0
    scorer = _scorer()
    total = 0.0
    for pred, ref in zip(predictions, references):
        total += scorer.score(ref or "", pred or "")["rougeL"].fmeasure
    return total / len(predictions)


def rouge_l_by_section(
    predictions: list[dict[str, str]], references: list[dict[str, str]]
) -> dict[str, float]:
    """Return ROUGE-L F1 per SOAP section plus an 'overall' concatenated score.

    Each prediction/reference is a dict keyed by SOAP section. Empty reference
    sections are skipped per section so absent sections do not deflate scores.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    scorer = _scorer()
    sums: dict[str, float] = {s: 0.0 for s in SOAP_SECTIONS}
    counts: dict[str, int] = {s: 0 for s in SOAP_SECTIONS}
    overall_sum = 0.0
    for pred, ref in zip(predictions, references):
        for section in SOAP_SECTIONS:
            ref_text = ref.get(section, "").strip()
            if not ref_text:
                continue
            score = scorer.score(ref_text, pred.get(section, ""))["rougeL"].fmeasure
            sums[section] += score
            counts[section] += 1
        full_ref = " ".join(ref.get(s, "") for s in SOAP_SECTIONS).strip()
        full_pred = " ".join(pred.get(s, "") for s in SOAP_SECTIONS).strip()
        overall_sum += scorer.score(full_ref, full_pred)["rougeL"].fmeasure
    result = {
        section: (sums[section] / counts[section] if counts[section] else 0.0)
        for section in SOAP_SECTIONS
    }
    result["overall"] = overall_sum / len(predictions) if predictions else 0.0
    return result
