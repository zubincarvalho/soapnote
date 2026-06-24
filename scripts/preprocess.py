"""Preprocess and cache all MTS-Dialog splits to data/processed/.

Reports label distribution so the alignment threshold can be sanity-checked.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SPLIT_FILES
from src.data.preprocessing import cache_split, load_cached

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    for split in SPLIT_FILES:
        cache_split(split)
        examples = load_cached(split)
        labels = Counter(u.label for ex in examples for u in ex.utterances)
        n_utt = sum(labels.values())
        print(f"\n[{split}] {len(examples)} dialogues, {n_utt} utterances")
        for label in ("S", "O", "A", "P", "none"):
            share = labels[label] / n_utt if n_utt else 0.0
            print(f"  {label:4s} {labels[label]:6d}  {share:5.1%}")


if __name__ == "__main__":
    main()
