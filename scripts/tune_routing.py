"""Tune beam-search routing hyperparameters lambda and K on validation.

Sweeps coherence weight lambda and beam width K, scoring routing accuracy against
gold per-utterance labels. Skips Stage 2 text generation, so the sweep evaluates the
router only. Writes a results table to results/pipeline/routing_tuning.json.

Usage: python scripts/tune_routing.py --model {tfidf,biobert} --limit 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, set_seed
from src.data.preprocessing import context_text, load_cached
from src.evaluation.section_accuracy import section_accuracy_by_section
from src.generation.flan_t5 import FlanT5Generator
from src.search.beam_routing import beam_route, greedy_route, soap_probs

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("tune_routing")

# Sweep lambda widely at the default width, plus one wider beam, to test whether
# any coherence weight reshapes the S-dominated routing. Kept small: beam routing
# calls the FLAN-T5 coherence scorer many times per utterance.
LAMBDAS: tuple[float, ...] = (0.0, 0.5, 2.0)
BEAM_WIDTHS: tuple[int, ...] = (4,)


def load_classifier(model: str):
    if model == "tfidf":
        from src.classifiers.tfidf_lr import TfidfLRClassifier

        return TfidfLRClassifier.load(RESULTS_DIR / "classifiers" / "tfidf_lr.pkl")
    from src.classifiers.biobert import BioBERTClassifier

    return BioBERTClassifier.load(RESULTS_DIR / "classifiers" / "biobert")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tfidf", "biobert"], default="tfidf")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=20, help="dialogues to sweep over")
    args = parser.parse_args()
    set_seed()

    from src.config import CONFIG

    classifier = load_classifier(args.model)
    generator = FlanT5Generator.load(RESULTS_DIR / "generation" / "flan_t5")

    # Stratify: prioritize O/A/P examples so the sweep exercises the hard sections,
    # then fill the remainder with Subjective examples. First-N is all-Subjective here.
    all_examples = load_cached(args.split)
    hard = [ex for ex in all_examples if ex.soap_section in ("O", "A", "P")]
    soft = [ex for ex in all_examples if ex.soap_section == "S"]
    examples = (hard + soft)[: args.limit]
    logger.info(
        "sweep subset: %d dialogues (%d O/A/P, %d S)",
        len(examples),
        sum(ex.soap_section in ("O", "A", "P") for ex in examples),
        sum(ex.soap_section == "S" for ex in examples),
    )

    # Precompute classifier probabilities once per dialogue; reuse across the grid.
    per_dialogue = []
    gold: list[str] = []
    for ex in examples:
        texts = [context_text(ex.utterances, i, CONFIG.context_window) for i in range(len(ex.utterances))]
        utt = [u.text for u in ex.utterances]
        probs = soap_probs(classifier, texts) if utt else []
        per_dialogue.append((utt, probs, [u.label for u in ex.utterances]))
        gold.extend(u.label for u in ex.utterances)

    results = []

    # Greedy reference (lambda has no effect; classifier argmax only).
    greedy_pred: list[str] = []
    for utt, probs, _ in per_dialogue:
        greedy_pred.extend(greedy_route(utt, probs) if utt else [])
    greedy_acc = section_accuracy_by_section(gold, greedy_pred)
    results.append({"method": "greedy", "lambda": None, "K": None, "accuracy": greedy_acc})
    logger.info("greedy overall routing acc %.4f", greedy_acc["overall"])

    for k in BEAM_WIDTHS:
        for lam in LAMBDAS:
            pred: list[str] = []
            for utt, probs, _ in per_dialogue:
                pred.extend(beam_route(utt, probs, generator, beam_width=k, lam=lam) if utt else [])
            acc = section_accuracy_by_section(gold, pred)
            results.append({"method": "beam", "lambda": lam, "K": k, "accuracy": acc})
            logger.info("beam K=%d lambda=%.2f overall routing acc %.4f", k, lam, acc["overall"])

    best = max(results, key=lambda r: r["accuracy"]["overall"])
    out_path = RESULTS_DIR / "pipeline" / f"routing_tuning_{args.model}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": args.model, "n_dialogues": len(examples), "grid": results, "best": best}, indent=2))

    print(f"\n=== Routing tuning ({args.model}, {len(examples)} dialogues) ===")
    print(f"  {'config':24s} {'overall':>8s} {'S':>6s} {'O':>6s} {'A':>6s} {'P':>6s}")
    for r in results:
        tag = "greedy" if r["method"] == "greedy" else f"beam K={r['K']} lambda={r['lambda']}"
        a = r["accuracy"]
        print(f"  {tag:24s} {a['overall']:8.4f} {a['S']:6.3f} {a['O']:6.3f} {a['A']:6.3f} {a['P']:6.3f}")
    bt = "greedy" if best["method"] == "greedy" else f"beam K={best['K']} lambda={best['lambda']}"
    print(f"\nBest: {bt} (overall acc {best['accuracy']['overall']:.4f})")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
