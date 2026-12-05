"""Routing error analysis on validation: by section, by dialogue length, and examples.

Usage: python scripts/routing_error_analysis.py [--model tfidf]
Uses cached probabilities from tune_structured_routing.py and the best configs in
sweep_<model>.json. Compares them with greedy and writes results/routing/ERRORS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, ROUTING_MODEL_PATH, SOAP_SECTIONS
from src.data.loader import ProcessedExample
from src.data.preprocessing import load_cached
from src.evaluation.section_accuracy import routing_metrics
from src.pipeline import route
from src.search.structured_routing import load_routing_model

ROUTING_DIR = RESULTS_DIR / "routing"
BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21+", 21, 10**9),
)
N_EXAMPLES = 10
SNIPPET_CHARS = 90


def best_config(results: list[dict], search: str) -> dict:
    """Highest macro F1 config of one search mode; ties keep grid order."""
    pool = [r for r in results if r["config"]["search"] == search]
    top = max(r["metrics"]["macro_f1"] for r in pool)
    return next(r for r in pool if r["metrics"]["macro_f1"] == top)["config"]


def routed(examples, probs, cfg, model) -> list[list[str]]:
    """Assignments for every example under one config."""
    return [
        route(ex, probs[ex.id], cfg["search"], routing_model=model, alpha=cfg.get("alpha"),
              mu=cfg.get("mu"), use_transitions=cfg.get("use_transitions"))
        for ex in examples
    ]


def entity_hits(ex: ProcessedExample, assignment: list[str]) -> tuple[int, int]:
    """Correct and total entity utterances in one dialogue."""
    pairs = [(u.label, a) for u, a in zip(ex.utterances, assignment) if u.label != "none"]
    return sum(g == a for g, a in pairs), len(pairs)


def bucket_of(n: int) -> str:
    return next(name for name, lo, hi in BUCKETS if lo <= n <= hi)


def fmt_rate(k: int, n: int) -> str:
    return f"{k / n:.3f} ({k}/{n})" if n else "n/a (0/0)"


def section_table(examples, systems: dict[str, list[list[str]]]) -> list[str]:
    gold = [u.label for ex in examples for u in ex.utterances]
    lines = ["| System | " + " | ".join(f"{s} rec" for s in SOAP_SECTIONS) + " | "
             + " | ".join(f"{s} prec" for s in SOAP_SECTIONS) + " | Overall acc |",
             "|---|" + "---|" * 9]
    for name, assigns in systems.items():
        m = routing_metrics(gold, [a for asg in assigns for a in asg])
        rec = [fmt_rate(m["correct"][s], m["gold_support"][s]) for s in SOAP_SECTIONS]
        prec = [fmt_rate(m["correct"][s], m["predicted_count"][s]) for s in SOAP_SECTIONS]
        lines.append(f"| {name} | " + " | ".join(rec + prec) + f" | {m['overall_accuracy']:.3f} |")
    return lines


def length_table(examples, systems: dict[str, list[list[str]]]) -> list[str]:
    lines = ["| Length | Dialogues | Entity utts | " + " | ".join(systems) + " |",
             "|---|---|---|" + "---|" * len(systems)]
    for name, lo, hi in BUCKETS:
        idx = [i for i, ex in enumerate(examples) if lo <= len(ex.utterances) <= hi]
        cells = []
        for assigns in systems.values():
            k = sum(entity_hits(examples[i], assigns[i])[0] for i in idx)
            n = sum(entity_hits(examples[i], assigns[i])[1] for i in idx)
            cells.append(fmt_rate(k, n))
        n_ent = sum(entity_hits(examples[i], systems["Greedy"][i])[1] for i in idx)
        lines.append(f"| {name} | {len(idx)} | {n_ent} | " + " | ".join(cells) + " |")
    return lines


def changed_dialogues(examples, greedy, new) -> list[tuple[int, int]]:
    """(index, change in correct entities) for dialogues where the change is nonzero."""
    out = []
    for i, ex in enumerate(examples):
        delta = entity_hits(ex, new[i])[0] - entity_hits(ex, greedy[i])[0]
        if delta:
            out.append((i, delta))
    return out


def pick_examples(changes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Up to N_EXAMPLES dialogues: the largest fixes and breaks, balanced when possible."""
    fixed = sorted([c for c in changes if c[1] > 0], key=lambda c: -c[1])
    broke = sorted([c for c in changes if c[1] < 0], key=lambda c: c[1])
    n_broke = min(len(broke), N_EXAMPLES // 2)
    n_fixed = min(len(fixed), N_EXAMPLES - n_broke)
    n_broke = min(len(broke), N_EXAMPLES - n_fixed)
    return fixed[:n_fixed] + broke[:n_broke]


def example_block(ex: ProcessedExample, greedy: list[str], new: list[str], delta: int) -> list[str]:
    kg, n = entity_hits(ex, greedy)
    kn, _ = entity_hits(ex, new)
    verdict = "fixed" if delta > 0 else "broke"
    lines = [
        f"### Dialogue {ex.id}: {verdict}, gold {ex.soap_section} ({ex.section_header}), "
        f"{len(ex.utterances)} utterances",
        "",
        f"Entity utterances correct: greedy {kg}/{n}, new {kn}/{n}.",
        "",
        "| # | Speaker | Gold | Greedy | New | Text |",
        "|---|---|---|---|---|---|",
    ]
    for j, (u, g, a) in enumerate(zip(ex.utterances, greedy, new)):
        text = u.text.replace("|", "/")
        text = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "..."
        mark = f"**{a}**" if a != g else a
        lines.append(f"| {j} | {u.speaker} | {u.label} | {g} | {mark} | {text} |")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tfidf", "biobert"], default="tfidf")
    args = parser.parse_args()

    examples = load_cached("validation")
    probs = json.loads((ROUTING_DIR / f"probs_{args.model}_validation.json").read_text())
    sweep = json.loads((ROUTING_DIR / f"sweep_{args.model}.json").read_text())["results"]
    model = load_routing_model(ROUTING_MODEL_PATH)

    vit_cfg = best_config(sweep, "viterbi")
    vote_cfg = best_config(sweep, "vote")
    greedy = routed(examples, probs, {"search": "greedy"}, model)
    viterbi = routed(examples, probs, vit_cfg, model)
    vote = routed(examples, probs, vote_cfg, model)
    vit_name = f"Viterbi α={vit_cfg['alpha']} μ={vit_cfg['mu']}"
    vote_name = f"Vote α={vote_cfg['alpha']}"
    systems = {"Greedy": greedy, vit_name: viterbi, vote_name: vote}

    changes = changed_dialogues(examples, greedy, viterbi)
    n_fixed = sum(1 for _, d in changes if d > 0)
    n_broke = sum(1 for _, d in changes if d < 0)
    by_gold: dict[str, list[int]] = {s: [0, 0] for s in SOAP_SECTIONS}
    for i, d in changes:
        by_gold[examples[i].soap_section][0 if d > 0 else 1] += 1

    doc = [
        "# Routing error analysis",
        "",
        f"Validation split, {args.model} classifier, generated by `scripts/routing_error_analysis.py`. "
        f"The main config is the best full Viterbi by validation macro F1: {vit_name}, transitions "
        f"{'on' if vit_cfg['use_transitions'] else 'off'}. The best vote config, {vote_name}, is shown "
        "next to it because it has the higher macro F1. Accuracy counts only entity utterances, gold not `none`.",
        "",
        "## By section",
        "",
        *section_table(examples, systems),
        "",
        "## By dialogue length",
        "",
        "Entity routing accuracy per bucket of utterances per dialogue.",
        "",
        *length_table(examples, systems),
        "",
        "## Where Viterbi changed greedy's result",
        "",
        f"Viterbi changed the number of correct entity utterances in {len(changes)} of {len(examples)} "
        f"dialogues: {n_fixed} fixed, with more correct, and {n_broke} broke, with fewer correct.",
        "",
        "| Gold section | Fixed | Broke |",
        "|---|---|---|",
        *[f"| {s} | {by_gold[s][0]} | {by_gold[s][1]} |" for s in SOAP_SECTIONS],
        "",
        f"## {N_EXAMPLES} example dialogues",
        "",
        "Largest fixes and breaks first. A changed assignment is in bold.",
        "",
    ]
    for i, d in pick_examples(changes):
        doc += example_block(examples[i], greedy[i], viterbi[i], d)

    out = ROUTING_DIR / "ERRORS.md"
    out.write_text("\n".join(doc))
    print(f"Wrote {out}: {len(changes)} changed dialogues, {n_fixed} fixed, {n_broke} broke")


if __name__ == "__main__":
    main()
