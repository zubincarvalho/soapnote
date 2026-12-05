"""Audit the per-utterance gold labels on train and validation.

Checks the "Known data facts" in CLAUDE.md against the cached processed splits:

- examples per gold SOAP section and per clinical header
- distinct non-'none' labels per dialogue, expected to always be 1
- non-'none' label share per section
- utterances per dialogue
- the fraction of utterances labeled 'none'
- transition counts between consecutive non-'none' labels, split by the speaker
  of the current utterance, with a START state
- whether the alignment threshold changes any label

Every rate is written next to its raw count and denominator. Writes
results/audit/label_audit.json. Never reads test_chat or test_sum.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS
from src.data.alignment import entity_span_overlap
from src.data.loader import ProcessedExample
from src.data.preprocessing import load_cached

AUDIT_SPLITS: tuple[str, ...] = ("train", "validation")
START: str = "START"
SPEAKERS: tuple[str, ...] = ("Doctor", "Patient")
LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21+", 21, 10**9),
)
THRESHOLDS_TO_CHECK: tuple[float, ...] = (0.01, 0.25, 0.5, 0.75, 1.0)


def rate(count: int, total: int) -> dict[str, float | int]:
    """Return a count, its denominator and the rate, 0.0 when total is 0."""
    return {"count": count, "total": total, "rate": count / total if total else 0.0}


def examples_per_section(examples: list[ProcessedExample]) -> dict[str, dict]:
    """Count examples by gold SOAP section, including 'none' for unmapped headers."""
    counts = Counter(ex.soap_section for ex in examples)
    keys = list(SOAP_SECTIONS) + ["none"]
    return {k: rate(counts.get(k, 0), len(examples)) for k in keys}


def examples_per_header(examples: list[ProcessedExample]) -> dict[str, dict]:
    """Count examples by clinical header and record the section each maps to."""
    counts = Counter(ex.section_header.upper() for ex in examples)
    sections = {ex.section_header.upper(): ex.soap_section for ex in examples}
    return {
        header: {"section": sections[header], **rate(n, len(examples))}
        for header, n in counts.most_common()
    }


def distinct_labels_per_dialogue(examples: list[ProcessedExample]) -> dict:
    """Histogram of distinct non-'none' labels per dialogue, plus mismatch checks.

    Also counts dialogues whose non-'none' labels differ from the example's
    gold section, which the known facts say should never happen.
    """
    histogram: Counter[int] = Counter()
    mismatched_ids: list[str] = []
    for ex in examples:
        labels = {u.label for u in ex.utterances if u.label != "none"}
        histogram[len(labels)] += 1
        if labels and labels != {ex.soap_section}:
            mismatched_ids.append(ex.id)
    n = len(examples)
    return {
        "histogram": {str(k): rate(v, n) for k, v in sorted(histogram.items())},
        "dialogues_with_more_than_one": rate(
            sum(v for k, v in histogram.items() if k > 1), n
        ),
        "dialogues_label_differs_from_gold_section": rate(len(mismatched_ids), n),
        "mismatched_ids": mismatched_ids,
    }


def label_shares(examples: list[ProcessedExample]) -> dict:
    """Return the none fraction and the per-section share of non-'none' labels."""
    labels = [u.label for ex in examples for u in ex.utterances]
    counts = Counter(labels)
    entity_total = sum(counts.get(s, 0) for s in SOAP_SECTIONS)
    return {
        "none_fraction": rate(counts.get("none", 0), len(labels)),
        "non_none_share": {s: rate(counts.get(s, 0), entity_total) for s in SOAP_SECTIONS},
    }


def utterances_per_dialogue(examples: list[ProcessedExample]) -> dict:
    """Summary statistics and length-bucket counts of utterances per dialogue."""
    lengths = [len(ex.utterances) for ex in examples]
    n = len(lengths)
    buckets = {
        name: rate(sum(1 for x in lengths if lo <= x <= hi), n)
        for name, lo, hi in LENGTH_BUCKETS
    }
    return {
        "dialogues": n,
        "utterances": sum(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "mean": statistics.mean(lengths),
        "median": statistics.median(lengths),
        "zero_utterance_dialogues": sum(1 for x in lengths if x == 0),
        "buckets": buckets,
    }


def transition_counts(examples: list[ProcessedExample]) -> dict:
    """Count transitions between consecutive non-'none' labels within each dialogue.

    'none' utterances are skipped. The first non-'none' label of a dialogue is a
    transition from START. Counts are keyed speaker -> prev -> cur, where speaker
    is the speaker of the current utterance.
    """
    states = (START,) + SOAP_SECTIONS
    table = {sp: {p: {c: 0 for c in SOAP_SECTIONS} for p in states} for sp in SPEAKERS}
    for ex in examples:
        prev = START
        for u in ex.utterances:
            if u.label == "none":
                continue
            table[u.speaker][prev][u.label] += 1
            prev = u.label
    non_start = sum(
        table[sp][p][c] for sp in SPEAKERS for p in SOAP_SECTIONS for c in SOAP_SECTIONS
    )
    self_transitions = sum(table[sp][k][k] for sp in SPEAKERS for k in SOAP_SECTIONS)
    from_start = sum(table[sp][START][c] for sp in SPEAKERS for c in SOAP_SECTIONS)
    return {
        "counts": table,
        "from_start": from_start,
        "self_transitions_among_non_start": rate(self_transitions, non_start),
    }


def threshold_sensitivity(examples: list[ProcessedExample]) -> dict:
    """Check whether the alignment threshold changes any label.

    Recomputes each utterance's entity-span overlap with the current alignment
    code. Reports the distinct overlap values, how many labels each threshold
    would produce, and whether the cached labels match the 0.5 recomputation.
    """
    overlap_values: Counter[float] = Counter()
    labeled_at: dict[str, int] = {str(t): 0 for t in THRESHOLDS_TO_CHECK}
    cache_mismatches = 0
    total = 0
    for ex in examples:
        for u in ex.utterances:
            total += 1
            score = entity_span_overlap(u.text, ex.section_text)
            overlap_values[score] += 1
            real_section = ex.soap_section in SOAP_SECTIONS
            for t in THRESHOLDS_TO_CHECK:
                if real_section and score >= t:
                    labeled_at[str(t)] += 1
            expected = ex.soap_section if real_section and score >= 0.5 else "none"
            if expected != u.label:
                cache_mismatches += 1
    return {
        "distinct_overlap_values": {str(k): v for k, v in sorted(overlap_values.items())},
        "non_none_labels_at_threshold": labeled_at,
        "cached_label_mismatches_vs_recomputed_at_0.5": rate(cache_mismatches, total),
    }


def audit_split(split: str) -> dict:
    """Run every audit on one split."""
    examples = load_cached(split)
    return {
        "examples": len(examples),
        "examples_per_section": examples_per_section(examples),
        "examples_per_header": examples_per_header(examples),
        "distinct_labels_per_dialogue": distinct_labels_per_dialogue(examples),
        "labels": label_shares(examples),
        "utterances_per_dialogue": utterances_per_dialogue(examples),
        "transitions": transition_counts(examples),
        "threshold_sensitivity": threshold_sensitivity(examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(RESULTS_DIR / "audit" / "label_audit.json"), help="output JSON"
    )
    args = parser.parse_args()

    report = {split: audit_split(split) for split in AUDIT_SPLITS}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    for split, r in report.items():
        print(f"\n=== {split}: {r['examples']} examples ===")
        for k, v in r["examples_per_section"].items():
            print(f"  examples {k}: {v['count']}/{v['total']} = {v['rate']:.4f}")
        d = r["distinct_labels_per_dialogue"]
        for k, v in d["histogram"].items():
            print(f"  dialogues with {k} distinct non-none labels: {v['count']}")
        print(f"  label differs from gold section: {d['dialogues_label_differs_from_gold_section']['count']}")
        nf = r["labels"]["none_fraction"]
        print(f"  none fraction: {nf['count']}/{nf['total']} = {nf['rate']:.4f}")
        for k, v in r["labels"]["non_none_share"].items():
            print(f"  non-none share {k}: {v['count']}/{v['total']} = {v['rate']:.4f}")
        st = r["transitions"]["self_transitions_among_non_start"]
        print(f"  self transitions: {st['count']}/{st['total']}")
        print(f"  overlap values: {r['threshold_sensitivity']['distinct_overlap_values']}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
