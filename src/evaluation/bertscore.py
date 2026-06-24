"""BERTScore F1 over predictions and references.

Secondary metric capturing semantic equivalence of clinical paraphrases. Loads
roberta-large on first call, so it is slower than ROUGE.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def bertscore_f1(
    predictions: list[str], references: list[str], lang: str = "en"
) -> float:
    """Return mean BERTScore F1 over aligned prediction/reference pairs.

    Pairs where both strings are empty are skipped. Returns 0.0 if no valid pairs.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    pairs = [
        (p, r)
        for p, r in zip(predictions, references)
        if (p or "").strip() or (r or "").strip()
    ]
    if not pairs:
        return 0.0
    from bert_score import score as bert_score_fn

    preds, refs = zip(*pairs)
    _, _, f1 = bert_score_fn(list(preds), list(refs), lang=lang, rescale_with_baseline=False)
    return float(f1.mean().item())
