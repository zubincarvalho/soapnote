"""Run the zero-shot GPT-4o-mini baseline on a split and save predictions.

Predictions are written to results/baseline/<split>_predictions.json in the shared
format consumed by scripts/evaluate.py. Requires OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS
from src.baselines.gpt_zeroshot import generate_note, normalize_note
from src.data.alignment import best_overlap
from src.data.preprocessing import load_cached, split_note_into_sections

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("run_baseline")


def route_by_overlap(utterances, predicted: dict[str, str]) -> list[str]:
    """Assign each utterance to the predicted section it overlaps most (else 'none')."""
    assignment: list[str] = []
    for u in utterances:
        scores = {s: best_overlap(u.text, predicted.get(s, "")) for s in SOAP_SECTIONS}
        best = max(scores, key=scores.get)
        assignment.append(best if scores[best] > 0 else "none")
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=None, help="cap dialogues for cost")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Export it before running the baseline.")

    examples = load_cached(args.split)
    if args.limit:
        examples = examples[: args.limit]

    predictions = []
    for i, ex in enumerate(examples):
        dialogue = "\n".join(f"{u.speaker}: {u.text}" for u in ex.utterances)
        raw = generate_note(dialogue)
        sections = split_note_into_sections(normalize_note(raw))
        if not any(sections.values()):
            logger.warning("no S/O/A/P headers parsed for %s", ex.id)
        predictions.append(
            {
                "id": ex.id,
                "raw_note": raw,
                "sections": sections,
                "assignment": route_by_overlap(ex.utterances, sections),
            }
        )
        if (i + 1) % 10 == 0:
            logger.info("baseline %d/%d", i + 1, len(examples))

    out_dir = RESULTS_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}_predictions.json"
    out_path.write_text(
        json.dumps({"split": args.split, "method": "gpt_zeroshot", "predictions": predictions}, indent=2)
    )
    print(f"Wrote {len(predictions)} predictions to {out_path}")
    print("Evaluate with: python scripts/evaluate.py "
          f"--predictions {out_path} --split {args.split}")


if __name__ == "__main__":
    main()
