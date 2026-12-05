"""Run the full two-stage pipeline on a split and save SOAP predictions.

Usage: python scripts/run_pipeline.py --search {greedy,beam,viterbi,vote}
    [--model {tfidf,biobert}] [--routing-only]
Loads the trained classifier and generator, routes each dialogue, generates
sections, and writes predictions for scripts/evaluate.py. With --routing-only the
generator is not loaded, sections are left empty and only assignments are saved.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG, RESULTS_DIR, ROUTING_MODEL_PATH, SOAP_SECTIONS, set_seed
from src.data.preprocessing import load_cached
from src.pipeline import SEARCH_MODES, run_pipeline
from src.search.structured_routing import load_routing_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def load_classifier(model: str):
    if model == "tfidf":
        from src.classifiers.tfidf_lr import TfidfLRClassifier

        return TfidfLRClassifier.load(RESULTS_DIR / "classifiers" / "tfidf_lr.pkl")
    from src.classifiers.biobert import BioBERTClassifier

    return BioBERTClassifier.load(RESULTS_DIR / "classifiers" / "biobert")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", choices=list(SEARCH_MODES), default="beam")
    parser.add_argument("--model", choices=["tfidf", "biobert"], default="tfidf")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--routing-only",
        action="store_true",
        help="skip generation and save assignments only; not valid with --search beam",
    )
    parser.add_argument("--alpha", type=float, default=None, help="prior correction, default CONFIG")
    parser.add_argument("--mu", type=float, default=None, help="coverage bonus, default CONFIG")
    parser.add_argument(
        "--no-transitions", action="store_true", help="viterbi without the transition term"
    )
    args = parser.parse_args()
    set_seed()
    if args.routing_only and args.search == "beam":
        parser.error("beam search scores with the generator, so it cannot run --routing-only")

    classifier = load_classifier(args.model)
    generator = None
    if not args.routing_only:
        from src.generation.flan_t5 import FlanT5Generator

        generator = FlanT5Generator.load(RESULTS_DIR / "generation" / "flan_t5")
    routing_model = None
    routing_settings: dict = {}
    if args.search in ("viterbi", "vote"):
        routing_model = load_routing_model(ROUTING_MODEL_PATH)
        routing_settings = {"alpha": CONFIG.routing_alpha if args.alpha is None else args.alpha}
        if args.search == "viterbi":
            routing_settings["mu"] = CONFIG.routing_mu if args.mu is None else args.mu
            routing_settings["use_transitions"] = (
                CONFIG.routing_use_transitions and not args.no_transitions
            )
        print(f"Routing: {routing_settings}")

    examples = load_cached(args.split)
    if args.limit:
        examples = examples[: args.limit]

    outputs = run_pipeline(
        examples,
        classifier,
        generator,
        search=args.search,
        routing_model=routing_model,
        routing_overrides=routing_settings,
    )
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
    method = f"{args.model}_{args.search}" + ("_routingonly" if args.routing_only else "")
    out_path = out_dir / f"{args.split}_{method}_predictions.json"
    out_path.write_text(
        json.dumps(
            {
                "split": args.split,
                "method": method,
                "routing": routing_settings,
                "predictions": predictions,
            },
            indent=2,
        )
    )
    print(f"Wrote {len(predictions)} predictions to {out_path}")
    flag = " --no-rouge" if args.routing_only else ""
    print(f"Evaluate with: python scripts/evaluate.py --predictions {out_path} --split {args.split}{flag}")


if __name__ == "__main__":
    main()
