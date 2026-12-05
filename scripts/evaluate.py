"""Evaluate a predictions file against a split's references.

Reports ROUGE-L overall and per section, BERTScore F1, and routing metrics:
per-section recall, precision and F1, macro F1 over S, O, A and P, and overall
section accuracy. Reads predictions in the shared format produced by
run_baseline.py and run_pipeline.py. Writes a metrics JSON next to the
predictions file.

With --no-rouge, ROUGE-L and BERTScore are skipped and only the routing metrics
are computed. That output goes to <name>_routing_metrics.json by default, so an
existing full <name>_metrics.json is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SOAP_SECTIONS
from src.data.preprocessing import load_cached, reference_sections
from src.evaluation.bertscore import bertscore_f1
from src.evaluation.rouge import rouge_l_by_section
from src.evaluation.section_accuracy import routing_metrics, section_accuracy_by_section

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def print_routing(rm: dict) -> None:
    """Print per-section recall, precision and F1 with raw counts, then macro F1."""
    print("Routing over %d entity utterances:" % rm["entities"])
    for s in SOAP_SECTIONS:
        print(
            f"  {s}: recall {rm['recall'][s]:.4f} ({rm['correct'][s]}/{rm['gold_support'][s]})"
            f"  precision {rm['precision'][s]:.4f} ({rm['correct'][s]}/{rm['predicted_count'][s]})"
            f"  F1 {rm['f1'][s]:.4f}"
        )
    print("Macro F1: %.4f" % rm["macro_f1"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="path to predictions JSON")
    parser.add_argument("--split", required=True)
    parser.add_argument("--no-bertscore", action="store_true", help="skip BERTScore")
    parser.add_argument(
        "--no-rouge",
        action="store_true",
        help="skip ROUGE-L and BERTScore and compute routing metrics only",
    )
    parser.add_argument("--out", default=None, help="metrics JSON path, optional")
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text())
    preds = payload["predictions"]
    examples = {ex.id: ex for ex in load_cached(args.split)}

    pred_sections: list[dict[str, str]] = []
    ref_sections: list[dict[str, str]] = []
    gold_labels: list[str] = []
    pred_labels: list[str] = []
    skipped = 0

    for p in preds:
        ex = examples[p["id"]]
        pred_sections.append({s: p["sections"].get(s, "") for s in SOAP_SECTIONS})
        ref_sections.append(reference_sections(ex))
        if "assignment" in p and len(p["assignment"]) == len(ex.utterances):
            gold_labels.extend(u.label for u in ex.utterances)
            pred_labels.extend(p["assignment"])
        else:
            skipped += 1
    if skipped:
        logging.warning("%d predictions lack a full-length assignment; excluded from routing metrics", skipped)

    metrics: dict = {}
    if not args.no_rouge:
        metrics["rougeL"] = rouge_l_by_section(pred_sections, ref_sections)

    if not args.no_rouge and not args.no_bertscore:
        full_pred = [" ".join(d[s] for s in SOAP_SECTIONS).strip() for d in pred_sections]
        full_ref = [" ".join(d[s] for s in SOAP_SECTIONS).strip() for d in ref_sections]
        metrics["bertscore_f1"] = bertscore_f1(full_pred, full_ref)

    if gold_labels:
        metrics["section_accuracy"] = section_accuracy_by_section(gold_labels, pred_labels)
        metrics["routing"] = routing_metrics(gold_labels, pred_labels)

    suffix = "_routing_metrics.json" if args.no_rouge else "_metrics.json"
    stem = Path(args.predictions).stem.replace("_predictions", "")
    out_path = Path(args.out) if args.out else Path(args.predictions).with_name(stem + suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))

    print(f"\n=== Metrics for {args.predictions} ({args.split}) ===")
    if "rougeL" in metrics:
        rouge = metrics["rougeL"]
        print("ROUGE-L overall: %.4f" % rouge["overall"])
        for s in SOAP_SECTIONS:
            print(f"  ROUGE-L {s}: {rouge[s]:.4f}")
    if "bertscore_f1" in metrics:
        print("BERTScore F1: %.4f" % metrics["bertscore_f1"])
    if "section_accuracy" in metrics:
        sa = metrics["section_accuracy"]
        print("Section accuracy overall: %.4f" % sa["overall"])
        for s in SOAP_SECTIONS:
            print(f"  Section acc {s}: {sa[s]:.4f}")
    if "routing" in metrics:
        print_routing(metrics["routing"])
    else:
        print("No routing assignments found; routing metrics skipped.")
    print(f"\nWrote metrics to {out_path}")


if __name__ == "__main__":
    main()
