"""Build results/routing/ABLATION.md from the sweep JSON files and the spring beam run.

Usage: python scripts/build_ablation.py
Reads results/routing/sweep_<model>.json and the spring beam routing metrics.
Selects each row's alpha and mu by validation macro F1. Writes markdown only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR
from src.data.preprocessing import load_cached

ROUTING_DIR = RESULTS_DIR / "routing"
BEAM_METRICS = {
    "tfidf": RESULTS_DIR / "pipeline" / "validation_tfidf_beam_routing_metrics.json",
    "biobert": RESULTS_DIR / "pipeline" / "validation_biobert_beam_routing_metrics.json",
}
CLASSIFIER_NAMES = {"tfidf": "TF-IDF + LR", "biobert": "BioBERT"}
RECALL_TARGET = 0.30
S_PRECISION_DROP = 0.05


def best(results: list[dict], **fixed) -> dict:
    """Highest macro F1 among results whose config matches fixed; ties keep grid order."""
    pool = [r for r in results if all(r["config"].get(k) == v for k, v in fixed.items())]
    top = max(r["metrics"]["macro_f1"] for r in pool)
    return next(r for r in pool if r["metrics"]["macro_f1"] == top)


def rate(m: dict, kind: str, section: str) -> str:
    """Format a recall or precision rate with its raw count."""
    c = m["correct"][section]
    denom = m["gold_support"][section] if kind == "recall" else m["predicted_count"][section]
    return f"{m[kind][section]:.3f} ({c}/{denom})"


def row(label: str, setting: str, m: dict) -> str:
    """One markdown table row."""
    return (
        f"| {label} | {setting} | {rate(m, 'recall', 'O')} | {rate(m, 'recall', 'A')} | "
        f"{rate(m, 'recall', 'P')} | {rate(m, 'precision', 'S')} | {rate(m, 'recall', 'S')} | "
        f"{m['macro_f1']:.4f} |"
    )


def setting(cfg: dict) -> str:
    """Readable alpha, mu and transitions setting."""
    parts = []
    if "alpha" in cfg:
        parts.append(f"α={cfg['alpha']}")
    if "mu" in cfg:
        parts.append(f"μ={cfg['mu']}")
    if "use_transitions" in cfg:
        parts.append("T on" if cfg["use_transitions"] else "T off")
    return ", ".join(parts) if parts else "n/a"


def criteria(m: dict, greedy: dict) -> list[tuple[str, bool, str]]:
    """Judge the three routing success criteria against greedy."""
    out = []
    out.append((
        "Macro F1 improves over greedy",
        m["macro_f1"] > greedy["macro_f1"],
        f"{m['macro_f1']:.4f} vs {greedy['macro_f1']:.4f}",
    ))
    recalls = {s: m["recall"][s] for s in ("O", "A", "P")}
    out.append((
        "O, A and P recall each above 0.30",
        all(v > RECALL_TARGET for v in recalls.values()),
        ", ".join(f"{s} {rate(m, 'recall', s)}" for s in recalls),
    ))
    drop = greedy["precision"]["S"] - m["precision"]["S"]
    out.append((
        "S precision drops by at most 0.05",
        drop <= S_PRECISION_DROP,
        f"{m['precision']['S']:.4f} vs {greedy['precision']['S']:.4f}, change {-drop:+.4f}",
    ))
    return out


def table(model: str) -> tuple[list[str], dict[str, dict]]:
    """Ablation table lines for one classifier, plus the selected rows by key."""
    sweep = json.loads((ROUTING_DIR / f"sweep_{model}.json").read_text())
    res = sweep["results"]
    beam = json.loads(BEAM_METRICS[model].read_text())["routing"]
    picks = {
        "greedy": next(r for r in res if r["config"]["search"] == "greedy"),
        "trans_only": best(res, search="viterbi", alpha=0.0, mu=0.0, use_transitions=True),
        "prior": best(res, search="viterbi", mu=0.0, use_transitions=True),
        "full": best(res, search="viterbi", use_transitions=True),
        "vote": best(res, search="vote"),
        "no_trans_prior": best(res, search="viterbi", mu=0.0, use_transitions=False),
        "no_trans_full": best(res, search="viterbi", use_transitions=False),
    }
    lines = [
        f"### {CLASSIFIER_NAMES[model]}",
        "",
        "| Routing | Setting | O rec | A rec | P rec | S prec | S rec | Macro F1 |",
        "|---|---|---|---|---|---|---|---|",
        row("Greedy", "n/a", picks["greedy"]["metrics"]),
        row("Beam K=4, spring", "λ=0.5", beam),
        row("Viterbi, transitions only", setting(picks["trans_only"]["config"]), picks["trans_only"]["metrics"]),
        row("+ prior correction", setting(picks["prior"]["config"]), picks["prior"]["metrics"]),
        row("+ coverage, full", setting(picks["full"]["config"]), picks["full"]["metrics"]),
        row("Dialogue vote + prior correction", setting(picks["vote"]["config"]), picks["vote"]["metrics"]),
        "",
        "Extra rows, without transitions, to isolate their effect:",
        "",
        "| Routing | Setting | O rec | A rec | P rec | S prec | S rec | Macro F1 |",
        "|---|---|---|---|---|---|---|---|",
        row("Prior correction only", setting(picks["no_trans_prior"]["config"]), picks["no_trans_prior"]["metrics"]),
        row("Prior correction + coverage", setting(picks["no_trans_full"]["config"]), picks["no_trans_full"]["metrics"]),
        "",
    ]
    return lines, picks


def criteria_lines(model: str, picks: dict[str, dict]) -> list[str]:
    """Criteria verdicts for the full Viterbi and the vote rows."""
    greedy = picks["greedy"]["metrics"]
    lines = [f"### {CLASSIFIER_NAMES[model]}", ""]
    for key, label in (("full", "Viterbi, full"), ("vote", "Dialogue vote + prior correction")):
        lines.append(f"{label}, {setting(picks[key]['config'])}:")
        lines.append("")
        for name, met, detail in criteria(picks[key]["metrics"], greedy):
            lines.append(f"- {name}: **{'met' if met else 'not met'}**. {detail}.")
        lines.append("- Overall ROUGE-L at or above 0.278: **pending**, needs T9.")
        lines.append("")
    return lines


def support_line() -> str:
    """Gold entity utterances and dialogues per section on validation."""
    examples = load_cached("validation")
    utts = Counter(u.label for ex in examples for u in ex.utterances if u.label != "none")
    dialogues = Counter(
        ex.soap_section for ex in examples if any(u.label != "none" for u in ex.utterances)
    )
    return ", ".join(f"{s} {utts[s]} utterances in {dialogues[s]} dialogues" for s in "SOAP")


def main() -> None:
    tfidf_lines, tfidf_picks = table("tfidf")
    biobert_lines, biobert_picks = table("biobert")
    doc = [
        "# Routing ablation",
        "",
        "Validation split only, 100 dialogues, 393 entity utterances. Generated by `scripts/build_ablation.py` from "
        "`results/routing/sweep_{tfidf,biobert}.json` and the spring beam predictions, scored by "
        "`scripts/evaluate.py --no-rouge`. Each row's α and μ are chosen by validation macro F1 within that row's "
        "family. Rates are shown with raw counts. Recall counts are correct/gold, precision counts are correct/predicted.",
        "",
        "## Tables",
        "",
        *tfidf_lines,
        *biobert_lines,
        "## Success criteria, against greedy with the same classifier",
        "",
        *criteria_lines("tfidf", tfidf_picks),
        *criteria_lines("biobert", biobert_picks),
        "## Noise caveat",
        "",
        f"Gold support on validation: {support_line()}. Every dialogue has a single gold section, so the effective "
        "sample for O, A and P is a handful of dialogues, and one dialogue can move a recall by 0.1 or more. "
        "α and μ were tuned and reported on the same 100 dialogues, so these numbers are optimistic. "
        "The MEDIQA test sets are the unbiased check and are untouched.",
        "",
    ]
    out = ROUTING_DIR / "ABLATION.md"
    out.write_text("\n".join(doc))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
