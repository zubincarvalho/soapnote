"""Build results/RESULTS.md from the metrics files written by scripts/evaluate.py.

Usage: python scripts/build_results.py
Every number comes from a metrics JSON in results/pipeline or results/baseline. A run
whose metrics file is missing is shown as pending. Writes markdown only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS

PIPELINE_DIR = RESULTS_DIR / "pipeline"
BASELINE_METRICS = RESULTS_DIR / "baseline" / "validation_metrics.json"
CLASSIFIER_NAMES = {"tfidf": "TF-IDF + LR", "biobert": "BioBERT"}
SEARCH_NAMES = {
    "greedy": "Greedy",
    "viterbi": "Viterbi, full",
    "vote": "Dialogue vote",
}
VALIDATION_RUNS = [(m, s) for m in ("tfidf", "biobert") for s in ("greedy", "viterbi", "vote")]
TEST_SPLITS = ("test_chat", "test_sum")
TEST_SEARCHES = ("greedy", "viterbi", "vote")
ROUGE_TARGET = 0.278
TABLE_HEAD = [
    "| Classifier | Routing | Setting | ROUGE-L | R-L S | R-L O | R-L A | R-L P | BERTScore F1 | Macro F1 | Section acc |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]


def load(path: Path) -> dict | None:
    """Parse a JSON file, or None if it does not exist."""
    return json.loads(path.read_text()) if path.exists() else None


def run_files(split: str, model: str, search: str) -> tuple[dict | None, dict]:
    """Metrics and routing settings for one pipeline run."""
    metrics = load(PIPELINE_DIR / f"{split}_{model}_{search}_metrics.json")
    preds = load(PIPELINE_DIR / f"{split}_{model}_{search}_predictions.json") or {}
    return metrics, preds.get("routing", {})


def setting(cfg: dict) -> str:
    """Readable routing setting."""
    parts = []
    if "alpha" in cfg:
        parts.append(f"α={cfg['alpha']}")
    if "mu" in cfg:
        parts.append(f"μ={cfg['mu']}")
    if "use_transitions" in cfg:
        parts.append("T on" if cfg["use_transitions"] else "T off")
    return ", ".join(parts) if parts else "n/a"


def metric_cells(m: dict | None) -> str:
    """ROUGE-L overall and per section, BERTScore, macro F1 and section accuracy cells."""
    if m is None:
        return " | ".join(["pending"] * 8)
    r = m["rougeL"]
    macro = f"{m['routing']['macro_f1']:.4f}" if "routing" in m else "n/a"
    acc = f"{m['section_accuracy']['overall']:.4f}" if "section_accuracy" in m else "n/a"
    rouge = [f"{r['overall']:.4f}", *(f"{r[s]:.4f}" for s in SOAP_SECTIONS)]
    return " | ".join([*rouge, f"{m['bertscore_f1']:.4f}", macro, acc])


def run_row(split: str, model: str, search: str) -> str:
    metrics, cfg = run_files(split, model, search)
    return f"| {CLASSIFIER_NAMES[model]} | {SEARCH_NAMES[search]} | {setting(cfg)} | {metric_cells(metrics)} |"


def validation_lines() -> list[str]:
    lines = ["## Validation, 100 dialogues", "", *TABLE_HEAD]
    lines += [run_row("validation", m, s) for m, s in VALIDATION_RUNS]
    baseline = load(BASELINE_METRICS)
    lines.append(f"| GPT-4o-mini zero-shot | n/a | n/a | {metric_cells(baseline)} |")
    lines += [
        "",
        "The zero-shot baseline has no classifier. Its routing metrics assign each utterance to the "
        "generated section it overlaps most, or `none`, so its macro F1 and section accuracy are not "
        "directly comparable to the pipeline rows. Each gold note has one section, and overall ROUGE-L "
        "compares the full generated note against it. GPT writes all four sections, so its overall "
        "ROUGE-L is below each of its per-section scores, which only score the gold section.",
        "",
    ]
    return lines


def criteria_lines() -> list[str]:
    """ROUGE-L criterion for every structured router run against the 0.278 target."""
    lines = [
        "## ROUGE-L success criterion",
        "",
        f"Overall ROUGE-L at or above {ROUGE_TARGET} on validation. The routing criteria are judged in "
        "`results/routing/ABLATION.md`.",
        "",
    ]
    for model in ("tfidf", "biobert"):
        for search in ("viterbi", "vote"):
            metrics, cfg = run_files("validation", model, search)
            label = f"{CLASSIFIER_NAMES[model]}, {SEARCH_NAMES[search]}, {setting(cfg)}"
            if metrics is None:
                lines.append(f"- {label}: **pending**.")
                continue
            value = metrics["rougeL"]["overall"]
            verdict = "met" if value >= ROUGE_TARGET else "not met"
            lines.append(f"- {label}: **{verdict}**, {value:.4f}.")
    lines.append("")
    return lines


def test_lines() -> list[str]:
    lines = [
        "## MEDIQA test sets, 200 dialogues each",
        "",
        "Run once with `scripts/run_final_test.sh`. Settings were fixed from validation before the run.",
        "",
    ]
    for split in TEST_SPLITS:
        lines += [f"### {split}", "", *TABLE_HEAD]
        lines += [run_row(split, "tfidf", s) for s in TEST_SEARCHES]
        lines.append("")
    return lines


def main() -> None:
    doc = [
        "# Results",
        "",
        "Generated by `scripts/build_results.py` from the metrics files in `results/pipeline/` and "
        "`results/baseline/`. Seeds fixed at 42. Stage 2 is FLAN-T5-base fine-tuned for 3 epochs, final "
        "train loss 2.0012 in `results/generation/train_run.log`. Routing settings are the validation "
        "macro F1 best per classifier from `results/routing/sweep_<model>.json`. Beam search was not "
        "rerun this quarter and is left out. Validation was used "
        "both to tune and to report, so validation numbers are optimistic.",
        "",
        "R-L S to R-L P are per-section ROUGE-L. Macro F1 is over S, O, A and P on entity utterances. "
        "Section acc is entity routing accuracy.",
        "",
        *validation_lines(),
        *criteria_lines(),
        *test_lines(),
        "## Detail",
        "",
        "- Routing ablation and routing success criteria: `results/routing/ABLATION.md`",
        "- Error analysis by section and dialogue length: `results/routing/ERRORS.md`",
        "- Label audit: `results/audit/AUDIT.md`",
        "",
        "## Reproduce",
        "",
        "    python scripts/tune_structured_routing.py --model tfidf",
        "    zsh results/routing/logs/t9_run.sh",
        "    python scripts/run_baseline.py --split validation",
        "    python scripts/evaluate.py --predictions results/baseline/validation_predictions.json --split validation",
        "    FINAL_TEST_GO=1 zsh scripts/run_final_test.sh",
        "    python scripts/build_ablation.py && python scripts/build_results.py",
        "",
    ]
    out = RESULTS_DIR / "RESULTS.md"
    out.write_text("\n".join(doc))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
