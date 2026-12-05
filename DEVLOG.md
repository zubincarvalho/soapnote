# DEVLOG

## T0

Environment set up in the main checkout. In this worktree `.venv` and `data/processed` are symlinks to it. `.venv/bin/python -m pytest -q` here: 19 passed.

Greedy validation numbers, copied from `results/pipeline/validation_tfidf_greedy_metrics.json` without rerunning:

| Metric | S | O | A | P | overall |
|---|---|---|---|---|---|
| ROUGE-L | 0.2804503464421719 | 0.008130081300813009 | 0.037209302325581395 | 0.004464285714285715 | 0.27837317927529176 |
| Section accuracy, per-section recall | 0.997134670487106 | 0.14285714285714285 | 0.1 | 0.058823529411764705 | 0.8956743002544529 |

BERTScore F1: 0.8831444382667542
