"""Fine-tune the FLAN-T5-base section generator on MTS-Dialog.

Builds (section-tagged source, reference section text) pairs from gold utterance
assignments and fine-tunes FLAN-T5-base. Saves the model under results/generation/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS, set_seed
from src.data.loader import ProcessedExample
from src.data.preprocessing import load_cached
from src.generation.flan_t5 import FlanT5Generator, format_source


def build_pairs(examples: list[ProcessedExample]) -> tuple[list[str], list[str]]:
    """Build (source, target) generator pairs from gold section assignments."""
    sources: list[str] = []
    targets: list[str] = []
    for ex in examples:
        if ex.soap_section not in SOAP_SECTIONS or not ex.section_text.strip():
            continue
        assigned = [u.text for u in ex.utterances if u.label == ex.soap_section]
        if not assigned:  # fall back to the whole dialogue when alignment is sparse
            assigned = [u.text for u in ex.utterances]
        sources.append(format_source(ex.soap_section, " ".join(assigned)))
        targets.append(ex.section_text)
    return sources, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    set_seed()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    examples = load_cached(args.split)
    sources, targets = build_pairs(examples)
    print(f"Training generator on {len(sources)} section pairs")

    generator = FlanT5Generator().train(sources, targets)
    save_path = RESULTS_DIR / "generation" / "flan_t5"
    generator.save(save_path)

    # Smoke check: generate one section from the first training example.
    if examples:
        ex = examples[0]
        demo = generator.generate_section(ex.soap_section, " ".join(u.text for u in ex.utterances))
        print(f"\nSample generation ({ex.soap_section}):\n{demo[:300]}")
    print(f"\nSaved generator to {save_path}")


if __name__ == "__main__":
    main()
