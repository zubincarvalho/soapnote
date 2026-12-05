# DEVLOG

## T0

Environment set up in the main checkout. In this worktree `.venv` and `data/processed` are symlinks to it. `.venv/bin/python -m pytest -q` here: 19 passed.

Greedy validation numbers, copied from `results/pipeline/validation_tfidf_greedy_metrics.json` without rerunning:

| Metric | S | O | A | P | overall |
|---|---|---|---|---|---|
| ROUGE-L | 0.2804503464421719 | 0.008130081300813009 | 0.037209302325581395 | 0.004464285714285715 | 0.27837317927529176 |
| Section accuracy, per-section recall | 0.997134670487106 | 0.14285714285714285 | 0.1 | 0.058823529411764705 | 0.8956743002544529 |

BERTScore F1: 0.8831444382667542

## T1

Added `scripts/audit_labels.py`. Ran `.venv/bin/python scripts/audit_labels.py`, which wrote `results/audit/label_audit.json`. Summary in `results/audit/AUDIT.md`. Only `train` and `validation` were read.

Result: the audit confirms every "Known data facts" item in CLAUDE.md.

- Examples per gold section, train: S 1080, O 34, A 53, P 34 of 1201. Validation: S 83, O 4, A 5, P 8 of 100. No header maps to `none`.
- Distinct non-none labels per dialogue, train: 0 for 181, 1 for 1020, 2 or more for 0. Validation: 0 for 14, 1 for 86, 2 or more for 0. Dialogues whose labels differ from the gold section: 0 in both splits.
- none fraction: train 5308 / 10735 = 0.4945, validation 383 / 776 = 0.4936.
- Non-none share, train: S 5189, O 60, A 112, P 66 of 5427, so S = 0.9561. Validation: S 349, O 7, A 20, P 17 of 393, so S = 0.8880.
- Utterances per dialogue: train median 6, mean 8.938, max 71. Validation median 5.5, mean 7.76, max 32.
- Transitions: 4407 / 4407 non-START train transitions and 307 / 307 validation transitions are self-transitions.
- Alignment threshold: overlap takes only the values 0.0 and 1.0. Thresholds 0.01 through 1.0 all give 5427 train and 393 validation non-none labels. Cached labels match a recomputation at 0.5 for all 10735 train and 776 validation utterances.

pytest: 19 passed.
