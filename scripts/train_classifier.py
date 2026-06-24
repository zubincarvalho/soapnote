"""Train a Stage 1 utterance classifier and report validation section accuracy.

Usage: python scripts/train_classifier.py --model {tfidf,biobert}
Saves the fitted model under results/classifiers/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, set_seed
from src.data.preprocessing import build_classifier_examples, load_cached
from src.evaluation.section_accuracy import section_accuracy_by_section

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tfidf", "biobert"], required=True)
    args = parser.parse_args()
    set_seed()

    train = load_cached("train")
    val = load_cached("validation")
    train_texts, train_labels = build_classifier_examples(train)
    val_texts, val_labels = build_classifier_examples(val)

    out_dir = RESULTS_DIR / "classifiers"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "tfidf":
        from src.classifiers.tfidf_lr import TfidfLRClassifier

        clf = TfidfLRClassifier().fit(train_texts, train_labels)
        save_path = out_dir / "tfidf_lr.pkl"
        clf.save(save_path)
    else:
        from src.classifiers.biobert import BioBERTClassifier

        clf = BioBERTClassifier().fit(train_texts, train_labels)
        save_path = out_dir / "biobert"
        clf.save(save_path)

    pred = clf.predict(val_texts)
    acc = section_accuracy_by_section(val_labels, pred)
    print(f"\n=== {args.model} validation section accuracy ===")
    print("overall: %.4f" % acc["overall"])
    for s in ("S", "O", "A", "P"):
        print(f"  {s}: {acc[s]:.4f}")
    print(f"\nSaved model to {save_path}")


if __name__ == "__main__":
    main()
