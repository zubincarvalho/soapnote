# Tasks

Work in order. Mark each `[x]` when done and its check passes. Log every run and number in `DEVLOG.md`.

## Setup

- [x] **T0 Environment.** Create a venv, install `requirements.txt`, run `scripts/download_data.py` and `scripts/preprocess.py`, and run `pytest`.
  Check: all existing tests pass. Copy the greedy validation numbers into DEVLOG.md from `results/pipeline/validation_tfidf_greedy_metrics.json`; do not rerun them.

- [x] **T1 Data audit.** Write `scripts/audit_labels.py`. Over `train` and `validation` it reports:
  - examples per gold SOAP section
  - distinct non-`none` labels per dialogue, expected to always be 1
  - non-`none` label share per section
  - utterances per dialogue
  - the fraction of utterances labeled `none`
  - transition counts between consecutive non-`none` labels, split by speaker

  Write `results/audit/label_audit.json` and a short `results/audit/AUDIT.md`.
  Check: the numbers confirm or contradict "Known data facts" in CLAUDE.md. **If they contradict, stop and report to Zubin.**

## Router

- [x] **T2 Metrics.** Add per-section precision and macro F1 to `src/evaluation/section_accuracy.py` with tests. Update `scripts/evaluate.py` to print and save them.
  Check: tests cover a hand-computed example. Recompute macro F1 for the saved spring greedy and beam predictions in `results/pipeline/*_predictions.json` and log it.

- [x] **T3 Routing model fit.** In `src/search/structured_routing.py`, implement `fit_routing_model`, `correct_priors` and JSON save and load. Fit on `train`.
  Check: priors sum to 1, every transition row sums to 1, and the model is saved to `results/routing/routing_model.json`.

- [x] **T4 Viterbi decoder.** Implement `viterbi_route` over the 32 augmented states, plus `vote_route`.
  Check: add tests in `tests/test_structured_routing.py`:
  - Viterbi matches brute-force search over all 4^m assignments for random inputs with m ≤ 6, both with and without the coverage term
  - with α = 0, μ = 0 and uniform transitions, Viterbi equals greedy
  - vote assigns one section to every span

- [x] **T5 Pipeline wiring.** Add `viterbi` and `vote` to `src/pipeline.py` and `scripts/run_pipeline.py`, and add `ROUTING_ALPHA` and `ROUTING_MU` to `CONFIG`.
  Check: `run_pipeline.py --search viterbi --limit 5` runs. If FLAN-T5 weights are missing, add a `--routing-only` flag that skips generation and saves assignments only.

## Experiments

- [x] **T6 Sweep.** Write `scripts/tune_structured_routing.py`. It is routing-only, so no generator is needed. Grid on `validation`:
  - α ∈ {0, 0.25, 0.5, 0.75, 1.0}
  - μ ∈ {0, 0.5, 1, 2}
  - transitions on or off
  - plus greedy and vote

  Save `results/routing/sweep_tfidf.json`, and run the same sweep with BioBERT if its weights are available.
  Check: every config reports per-section recall and precision, macro F1 and overall accuracy.

- [x] **T7 Ablation table.** From the sweep, fill the table below in `results/routing/ABLATION.md`, using the best α and μ by validation macro F1:

  | Routing | O rec | A rec | P rec | S prec | Macro F1 |
  |---|---|---|---|---|---|
  | Greedy | | | | | |
  | Beam K=4, spring | | | | | |
  | Viterbi, transitions only | | | | | |
  | + prior correction | | | | | |
  | + coverage, full | | | | | |
  | Dialogue vote + prior correction | | | | | |

  State which success criteria in CLAUDE.md were met. Real numbers only.

- [ ] **T8 Error analysis.** Using the best config, report routing accuracy by section and by dialogue length bucket (1-5, 6-10, 11-20, 21+ utterances), plus 10 example dialogues where the new router fixed or broke greedy's decision. Save `results/routing/ERRORS.md`.

## Only when Zubin says go

- [ ] **T9 Generation.** Retrain FLAN-T5 if weights are missing, run the full pipeline with the best router on `validation`, and report ROUGE-L and BERTScore per section.
- [ ] **T10 Zero-shot baseline.** Needs `OPENAI_API_KEY`. Run `scripts/run_baseline.py` on `validation` and evaluate it.
- [ ] **T11 Final test.** Evaluate the best config once on `test_chat` and `test_sum`.
- [ ] **T12 Results writeup.** Update `results/RESULTS.md` with a fall section, real numbers only.
