"""Routing-only grid search for the structured router on the validation split.

Usage: python scripts/tune_structured_routing.py --model {tfidf,biobert}
Computes classifier probabilities once per dialogue, then scores greedy, vote for
each alpha, and Viterbi for every alpha, mu and transitions setting. Writes
results/routing/sweep_<model>.json and the cached probabilities. No generator.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, ROUTING_MODEL_PATH, set_seed
from src.data.loader import ProcessedExample
from src.data.preprocessing import load_cached
from src.evaluation.section_accuracy import routing_metrics
from src.pipeline import example_probs, route
from src.search.structured_routing import RoutingModel, load_routing_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("tune_structured_routing")

ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
MUS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
TRANSITIONS: tuple[bool, ...] = (True, False)
SPLIT = "validation"


def load_classifier(model: str):
    """Load the saved TF-IDF or BioBERT classifier."""
    if model == "tfidf":
        from src.classifiers.tfidf_lr import TfidfLRClassifier

        return TfidfLRClassifier.load(RESULTS_DIR / "classifiers" / "tfidf_lr.pkl")
    from src.classifiers.biobert import BioBERTClassifier

    return BioBERTClassifier.load(RESULTS_DIR / "classifiers" / "biobert")


def grid() -> list[dict]:
    """Return every config to score: greedy, vote per alpha, Viterbi per alpha, mu, transitions."""
    configs: list[dict] = [{"search": "greedy"}]
    configs += [{"search": "vote", "alpha": a} for a in ALPHAS]
    configs += [
        {"search": "viterbi", "alpha": a, "mu": m, "use_transitions": t}
        for t in TRANSITIONS
        for a in ALPHAS
        for m in MUS
    ]
    return configs


def config_name(cfg: dict) -> str:
    """Short readable name for a config."""
    if cfg["search"] == "greedy":
        return "greedy"
    if cfg["search"] == "vote":
        return f"vote a={cfg['alpha']}"
    trans = "on" if cfg["use_transitions"] else "off"
    return f"viterbi a={cfg['alpha']} mu={cfg['mu']} T={trans}"


def assignments_for(
    cfg: dict,
    examples: list[ProcessedExample],
    probs: list[list[dict[str, float]]],
    model: RoutingModel,
) -> list[list[str]]:
    """Route every example under one config, reusing the cached probabilities."""
    return [
        route(
            ex,
            p,
            cfg["search"],
            routing_model=model,
            alpha=cfg.get("alpha"),
            mu=cfg.get("mu"),
            use_transitions=cfg.get("use_transitions"),
        )
        for ex, p in zip(examples, probs)
    ]


def score(examples: list[ProcessedExample], assignments: list[list[str]]) -> dict:
    """Routing metrics over all entity utterances of the split."""
    gold = [u.label for ex in examples for u in ex.utterances]
    pred = [a for assignment in assignments for a in assignment]
    return routing_metrics(gold, pred)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tfidf", "biobert"], default="tfidf")
    args = parser.parse_args()
    set_seed()

    examples = load_cached(SPLIT)
    model = load_routing_model(ROUTING_MODEL_PATH)
    classifier = load_classifier(args.model)
    probs = [example_probs(ex, classifier) for ex in examples]
    logger.info("computed probabilities for %d %s dialogues", len(examples), SPLIT)

    out_dir = RESULTS_DIR / "routing"
    out_dir.mkdir(parents=True, exist_ok=True)
    probs_path = out_dir / f"probs_{args.model}_{SPLIT}.json"
    probs_path.write_text(
        json.dumps({ex.id: p for ex, p in zip(examples, probs)}, indent=1)
    )

    results = []
    for cfg in grid():
        metrics = score(examples, assignments_for(cfg, examples, probs, model))
        results.append({"name": config_name(cfg), "config": cfg, "metrics": metrics})

    viterbi = [r for r in results if r["config"]["search"] == "viterbi"]
    best_macro = max(r["metrics"]["macro_f1"] for r in viterbi)
    tied = [r["name"] for r in viterbi if r["metrics"]["macro_f1"] == best_macro]
    payload = {
        "split": SPLIT,
        "classifier": args.model,
        "routing_model": str(ROUTING_MODEL_PATH.relative_to(RESULTS_DIR.parent)),
        "grid": {"alpha": ALPHAS, "mu": MUS, "use_transitions": TRANSITIONS},
        "selection": "highest validation macro F1 among Viterbi configs; ties keep grid order",
        "best_viterbi": tied[0],
        "best_viterbi_ties": tied,
        "results": results,
    }
    sweep_path = out_dir / f"sweep_{args.model}.json"
    sweep_path.write_text(json.dumps(payload, indent=2))

    print(f"{'config':34s} {'O rec':>11s} {'A rec':>11s} {'P rec':>11s} {'S prec':>15s} {'macroF1':>8s} {'acc':>6s}")
    for r in results:
        m = r["metrics"]
        c, g, n = m["correct"], m["gold_support"], m["predicted_count"]
        print(
            f"{r['name']:34s} "
            f"{m['recall']['O']:.3f} {c['O']:>2d}/{g['O']:<2d} "
            f"{m['recall']['A']:.3f} {c['A']:>2d}/{g['A']:<2d} "
            f"{m['recall']['P']:.3f} {c['P']:>2d}/{g['P']:<2d} "
            f"{m['precision']['S']:.4f} {c['S']:>3d}/{n['S']:<3d} "
            f"{m['macro_f1']:.4f} {m['overall_accuracy']:.4f}"
        )
    print(f"\nBest Viterbi by macro F1 ({best_macro:.4f}): {tied[0]}  ties: {len(tied)}")
    print(f"Wrote {sweep_path} and {probs_path}")


if __name__ == "__main__":
    main()
