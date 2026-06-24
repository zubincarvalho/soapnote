"""Run the full two-stage pipeline on a split and save SOAP predictions.

Usage: python scripts/run_pipeline.py --search {beam,greedy} [--model {tfidf,biobert}]
Loads the trained classifier and generator, routes each dialogue, generates
sections, and writes predictions for scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS, set_seed
from src.data.preprocessing import load_cached
from src.generation.flan_t5 import FlanT5Generator
from src.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def load_classifier(model: str):
    if model == "tfidf":
        from src.classifiers.tfidf_lr import TfidfLRClassifier

        return TfidfLRClassifier.load(RESULTS_DIR / "classifiers" / "tfidf_lr.pkl")
    from src.classifiers.biobert import BioBERTClassifier

    return BioBERTClassifier.load(RESULTS_DIR / "classifiers" / "biobert")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", choices=["beam", "greedy"], default="beam")
    parser.add_argument("--model", choices=["tfidf", "biobert"], default="tfidf")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    set_seed()

    classifier = load_classifier(args.model)
    generator = FlanT5Generator.load(RESULTS_DIR / "generation" / "flan_t5")

    examples = load_cached(args.split)
    if args.limit:
        examples = examples[: args.limit]

    outputs = run_pipeline(examples, classifier, generator, search=args.search)
    predictions = [
        {
            "id": ex.id,
            "sections": {s: out.sections.get(s, "") for s in SOAP_SECTIONS},
            "assignment": out.assignment,
        }
        for ex, out in zip(examples, outputs)
    ]

    out_dir = RESULTS_DIR / "pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}_{args.model}_{args.search}_predictions.json"
    out_path.write_text(
        json.dumps(
            {"split": args.split, "method": f"{args.model}_{args.search}", "predictions": predictions},
            indent=2,
        )
    )
    print(f"Wrote {len(predictions)} predictions to {out_path}")
    print(f"Evaluate with: python scripts/evaluate.py --predictions {out_path} --split {args.split}")


if __name__ == "__main__":
    main()
