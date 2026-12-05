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

## T2

Added `section_precision`, `f1_score` and `routing_metrics` to `src/evaluation/section_accuracy.py`. Existing functions are unchanged. Precision for section k: among entity utterances, gold not `none`, that are predicted k, the fraction whose gold is k. A section never predicted on an entity gets precision 0.0. Macro F1 is the unweighted mean of the S, O, A and P F1 scores. Gold `none` utterances are excluded.

`scripts/evaluate.py` now prints and saves a `routing` block with recall, precision, F1, macro F1 and the raw counts. New `--no-rouge` flag skips ROUGE-L and BERTScore and writes `<name>_routing_metrics.json`, so the spring `<name>_metrics.json` files are not overwritten. New `--out` flag overrides the path. It also warns when a prediction has no full-length assignment.

Tests: `tests/test_routing_metrics.py` with a hand-computed 9-utterance example, macro F1 29/56, including A never predicted on an entity, so precision 0.0 without error. pytest: 25 passed.

Ran `.venv/bin/python scripts/evaluate.py --predictions results/pipeline/<name>_predictions.json --split validation --no-rouge` on the four spring files. 393 entity utterances in each. Recall is identical to `section_accuracy` in the saved spring metrics for all four files.

| Predictions | S rec | O rec | A rec | P rec | S prec | O prec | A prec | P prec | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| tfidf greedy | 0.9971 (348/349) | 0.1429 (1/7) | 0.1000 (2/20) | 0.0588 (1/17) | 0.8969 (348/388) | 1.0000 (1/1) | 0.6667 (2/3) | 1.0000 (1/1) | 0.3698 |
| tfidf beam | 1.0000 (349/349) | 0.1429 (1/7) | 0.1000 (2/20) | 0.0588 (1/17) | 0.8972 (349/389) | 1.0000 (1/1) | 1.0000 (2/2) | 1.0000 (1/1) | 0.3722 |
| biobert greedy | 0.9943 (347/349) | 0.1429 (1/7) | 0.1000 (2/20) | 0.0000 (0/17) | 0.8990 (347/386) | 1.0000 (1/1) | 0.4000 (2/5) | 0.0000 (0/1) | 0.3386 |
| biobert beam | 0.9971 (348/349) | 0.1429 (1/7) | 0.0000 (0/20) | 0.0000 (0/17) | 0.8946 (348/389) | 1.0000 (1/1) | 0.0000 (0/3) | 0.0000 (0/0) | 0.2983 |

Per-section F1, tfidf greedy: S 0.9444, O 0.2500, A 0.1739, P 0.1111. tfidf beam: S 0.9458, O 0.2500, A 0.1818, P 0.1111. biobert greedy: S 0.9442, O 0.2500, A 0.1600, P 0.0000. biobert beam: S 0.9431, O 0.2500, A 0.0000, P 0.0000.

Baseline for the success criteria: tfidf greedy macro F1 0.3698 and S precision 0.8969.

## T3 Routing model fit

- Added `src/search/structured_routing.py` with `RoutingModel`, `fit_routing_model`, `correct_priors`, `check_normalized` and JSON save and load. Added `scripts/fit_routing_model.py`.
- Priors use add-one smoothing over S, O, A and P. Transitions count consecutive non-`none` gold labels within a dialogue, skip `none`, condition on the current speaker and use add-one smoothing. Rows exist for `Doctor` and `Patient` and for prev in START, S, O, A, P. An unknown speaker at decode time gets a uniform transition.
- Ran `.venv/bin/python scripts/fit_routing_model.py` on `train`: 1201 examples, 5427 non-`none` utterances. Label counts: S 5189, A 112, P 66, O 60.
- Priors: S 0.9556, O 0.0112, A 0.0208, P 0.0123. Priors and every transition row sum to 1.
- Self-transitions, Doctor: S 0.9987, O 0.9062, A 0.9400, P 0.8966. Patient: S 0.9984, O 0.4000, A 0.8571, P 0.8421.
- Of 4407 consecutive non-`none` label pairs in train, 0 change section. This matches the single-section fact in CLAUDE.md. Every off-diagonal transition probability is pure smoothing mass.
- Saved to `results/routing/routing_model.json`.

## T4 Viterbi decoder

- Added `viterbi_route` over states (section, covered subset of O, A, P), 32 states at most. The coverage bonus mu * |C| is added only when choosing the final state. Back-pointers recover the assignment. With `use_transitions=False` the transition term is 0. Added `vote_route`, which assigns every span `argmax_k sum_i log p~(k|s_i)`.
- `tests/test_structured_routing.py`: brute force over all 4^m assignments for m 1 to 6, mu in 0 and 1.5, alpha in 0 and 0.7, transitions on and off, 3 random seeded cases each. Also: uniform transitions with alpha 0 and mu 0 equal greedy for m 1 to 19, vote gives one section to all spans, empty dialogues return [], a hand-counted fit example and a JSON round trip.
- `pytest`: 75 passed. Of those, 56 are in the new file.

## Merge, Session C

- Merged `fall/t1-t2` and `fall/t3-t4` into `fall-router`. Session B had left T3 and T4 uncommitted, so Session C committed them on `fall/t3-t4` first. Before that commit, `scripts/fit_routing_model.py` was rerun, and the committed `results/routing/routing_model.json` comes from that rerun. Its priors and self-transitions in the log match the T3 entry above.
- Reviewed the code: the metrics definitions, the fit and Viterbi match CLAUDE.md. `results/audit/AUDIT.md` confirms the "Known data facts", so router work continues.
- pytest after merge: 81 passed.

## T5 Pipeline wiring

- `src/config.py`: added `routing_alpha`, `routing_mu` and `routing_use_transitions` to `CONFIG`, plus `ROUTING_MODEL_PATH`. The defaults start at alpha 0, mu 0 with transitions on, and T6 sets the tuned values.
- `src/pipeline.py`: added `SEARCH_MODES`, `route()` to dispatch greedy, beam, viterbi and vote, and `example_probs()`. `run_example` and `run_pipeline` take an optional `routing_model`. With `generator=None`, routing runs and the sections stay empty. Greedy and beam call the same functions as before.
- `scripts/run_pipeline.py`: `--search` now accepts greedy, beam, viterbi and vote. Added `--routing-only`, which never loads FLAN-T5, rejects `--search beam` and writes `<split>_<model>_<search>_routingonly_predictions.json`.
- `tests/test_pipeline_routing.py`: covers the dispatch, routing-only output, an alpha=1 case that flips S to O, and the error cases. pytest: 90 passed.
- Ran `run_pipeline.py --search viterbi --model tfidf --split validation --limit 5` with FLAN-T5: it finished in 49.7 s wall time. Also ran the `--routing-only` variant. Both smoke outputs were moved to `results/routing/logs/` so they are not mistaken for full T9 runs.
- Regression check: `--search greedy --routing-only` on all 100 validation dialogues gave assignments identical to the spring `validation_tfidf_greedy_predictions.json` in 100 of 100 dialogues. `evaluate.py --no-rouge` on it gives macro F1 0.3698, S precision 0.8969 (348/388), and O, A, P recall 1/7, 2/20, 1/17, matching T2.

## T6 Sweep

- Added `scripts/tune_structured_routing.py`. It only routes and never loads the generator. Probabilities are computed once per dialogue, cached to `results/routing/probs_<model>_validation.json`, and reused for all 46 configs: greedy, vote for 5 alphas, and Viterbi over alpha {0, 0.25, 0.5, 0.75, 1.0} × mu {0, 0.5, 1, 2} × transitions on or off. Only `validation` was used.
- Ran `--model tfidf` and `--model biobert`. Outputs: `results/routing/sweep_{tfidf,biobert}.json`, with full console tables in `results/routing/logs/sweep_*.log`. Each config has per-section recall, precision and F1, the raw counts, macro F1 and overall accuracy.
- Consistency checks: in the sweep, TF-IDF greedy gives macro F1 0.3698 and S precision 348/388, and BioBERT greedy gives 0.3386 and 347/386, both matching T2. Viterbi with alpha 0, mu 0 and transitions off equals greedy for both classifiers, as it should.
- TF-IDF best Viterbi by macro F1 is alpha 0.5, mu 2.0, transitions on, at 0.6567 with no tie. Its rates are O 4/7, A 9/20, P 10/17 and S precision 339/350. mu 2.0 is the edge of the grid. TF-IDF vote with alpha 0.5 scores higher, 0.6804.
- BioBERT best Viterbi is alpha 0.75, mu 2.0, transitions on, at 0.5852. BioBERT's best vote is alpha 0.75 at 0.5305.
- Finding: transitions alone hurt. With alpha 0 and mu 0, Viterbi with transitions routes everything to S, with O, A and P recall 0/7, 0/20, 0/17 and macro F1 0.2352, below greedy's 0.3698. Fitted START rows: Doctor S 0.8539, Patient S 0.9588. Self-transitions: S 0.9987 Doctor and 0.9984 Patient, against O 0.9062 Doctor and 0.4000 Patient. The START row re-applies the class prior, and the smoothed self-transitions of the rare sections charge a per-utterance penalty. Prior correction at alpha ≥ 0.5 is what offsets this.
- Set the `CONFIG` defaults to the TF-IDF best full Viterbi: `routing_alpha` 0.5, `routing_mu` 2.0, `routing_use_transitions` True. pytest: 90 passed.

## T7 Ablation table

- Added `scripts/build_ablation.py`. It reads `sweep_{tfidf,biobert}.json` and the spring beam routing metrics from T2, `results/pipeline/validation_{tfidf,biobert}_beam_routing_metrics.json`, picks each row by validation macro F1 within its family, judges the criteria, and writes `results/routing/ABLATION.md`. The Findings section at the end of that file was written by hand from the generated numbers.
- TF-IDF results, macro F1: greedy 0.3698, spring beam 0.3722, transitions only 0.2352, + prior correction 0.6171 at α 0.5, full 0.6567 at α 0.5 and μ 2.0, vote 0.6804 at α 0.5.
- BioBERT results, macro F1: greedy 0.3386, spring beam 0.2983, transitions only 0.2352, + prior correction 0.5122 at α 0.75, full 0.5852 at α 0.75 and μ 2.0, vote 0.5305 at α 0.75.
- Criteria for the TF-IDF full Viterbi: macro F1 met. O, A and P recall above 0.30 met, at 4/7, 9/20 and 10/17. S precision met, rising from 0.8969 to 0.9686. ROUGE-L pending until T9. The TF-IDF vote meets the same three. With BioBERT, full Viterbi meets all three, and the vote misses O recall at 1/7.
- The vote wins for TF-IDF. μ 0 does not win: μ 2.0, the top of the grid, is best for both classifiers.

## T8 Error analysis

- Added `scripts/routing_error_analysis.py`. It reuses `probs_tfidf_validation.json` and selects the best Viterbi and best vote from `sweep_tfidf.json`. Ran `--model tfidf` to write `results/routing/ERRORS.md`. The Observations section in that file was written by hand.
- Main config: Viterbi with α 0.5, μ 2.0 and transitions on. The vote at α 0.5 is shown next to it.
- By length, entity accuracy for greedy, then Viterbi, then vote:
  - 1-5: 49/57, 46/57, 45/57
  - 6-10: 81/102, 95/102, 97/102
  - 11-20: 147/159, 146/159, 148/159
  - 21+: 75/75 for all three
- Viterbi changes the correct-entity count in 14 of 100 dialogues. 7 are fixed: 1 O, 2 A and 4 P. 7 are broken, all S. Two broken S cases are new prescriptions under a MEDICATIONS header. One is a burn exam finding under GENHX, and in dialogue 63 the coverage bonus splits an S dialogue into O then A.
- Greedy's length-bucket accuracies here differ from the progress report's 0.731 for 6-10 and 0.900 for 11-20. Flagged in ERRORS.md and not resolved.
- pytest: 90 passed.

## Session D, 2026-12-04

- Zubin asked to drop the spring labels from experiments and report everything as current, to run T9 to T12, and to launch the demo. Zubin approved T11 in chat on 2026-12-04.
- So no table carries an old number under a current label, greedy was rerun for both classifiers. The TF-IDF greedy rerun reproduces the committed predictions and generation metrics exactly: ROUGE-L 0.2784, BERTScore 0.8831. Beam search was not rerun because of the deadline, so it is left out of `ABLATION.md` and `RESULTS.md`. Its code is kept as a baseline.

## T9 Generation

- `scripts/run_pipeline.py`: added `--alpha`, `--mu` and `--no-transitions`, passed through `run_pipeline` as `routing_overrides`, since `CONFIG` is frozen. The settings used are saved under `routing` in the predictions JSON. A BioBERT Viterbi routing-only check at α 0.75, μ 2.0 gave macro F1 0.5852, matching the sweep.
- Ran `results/routing/logs/t9_run.sh` on `validation` with FLAN-T5, with each classifier's best settings from T6. Each run took about 5 minutes. Log: `results/routing/logs/t9_run.log`.
- Overall ROUGE-L and BERTScore F1:
  - TF-IDF greedy 0.2784, 0.8831. Viterbi α 0.5, μ 2.0: 0.2754, 0.8824. Vote α 0.5: 0.2842, 0.8833.
  - BioBERT greedy 0.2783, 0.8831. Viterbi α 0.75, μ 2.0: 0.2833, 0.8838. Vote α 0.75: 0.2846, 0.8839.
- The ROUGE-L criterion, 0.278 or more, is met by TF-IDF vote, BioBERT Viterbi and BioBERT vote, and missed by TF-IDF Viterbi.
- Per-section ROUGE-L for TF-IDF vote: S 0.2481, O 0.0544, A 0.2650, P 0.1435. For TF-IDF greedy: S 0.2805, O 0.0081, A 0.0372, P 0.0045.
- `scripts/build_ablation.py` now adds generation tables and fills the ROUGE-L criterion from the T9 metrics, but only when a run's saved settings match the selected sweep row. It keeps the hand-written Findings section.

## T10 Zero-shot baseline

- `httpx` 0.28 breaks `openai` 1.37.1 with an unexpected `proxies` argument. Pinned `httpx==0.27.2` in `requirements.txt`.
- The first run parsed every note as empty and scored 0, because GPT writes markdown headers like `**S: Subjective**`. Added `normalize_note` in `src/baselines/gpt_zeroshot.py`, used before `split_note_into_sections`, with a test. The shared parser that also reads gold notes is unchanged. `run_baseline.py` now saves the raw note as `raw_note`.
- Rerun on all 100 validation dialogues, every note with all four sections parsed: ROUGE-L overall 0.1334, per section S 0.2291, O 0.4503, A 0.1684, P 0.1903. BERTScore F1 0.8580. Macro F1 0.2960 under overlap routing. Overall ROUGE-L is lower than every section because GPT writes four sections and each gold note has one.

## Demo

- `web/app.py` routes with the structured router, Viterbi by default, and Greedy or Vote from a new Router control. `--router` sets the default. The response has `routed`, one entry per utterance with speaker, text and section, shown in a Routing panel under the note. Section text is still grounded in the form fields as before.
- Added `tests/test_web_demo.py` with stub models. Checked against the real models on port 8000: all three routers return 200 and an unknown router returns 422.
- pytest: 97 passed.

## T11 Final test

- Zubin approved T11 in chat on 2026-12-04. Ran `scripts/run_final_test.sh` once per test set, both in parallel, with settings fixed from validation beforehand: TF-IDF greedy, Viterbi at α 0.5, μ 2.0 with transitions on, and the vote at α 0.5. The script refuses to run unless `FINAL_TEST_GO=1` is set. Logs: `results/routing/logs/t11_test_{chat,sum}.log`. Both exited 0.
- `test_sum`, 200 dialogues, gold support S 839, O 28, A 32, P 16:
  - Greedy: macro F1 0.3508, O, A and P recall 0.143, 0.062, 0.062, S precision 0.926, ROUGE-L 0.2711, BERTScore 0.8772.
  - Viterbi: macro F1 0.6055, recall 0.429, 0.406, 0.375, S precision 0.963, ROUGE-L 0.2675, BERTScore 0.8762.
  - Vote: macro F1 0.6203, recall 0.536, 0.312, 0.500, S precision 0.965, ROUGE-L 0.2711, BERTScore 0.8770.
- `test_chat`, 200 dialogues, gold support S 775, O 14, A 21, P 25:
  - Greedy: macro F1 0.3734, recall 0.357, 0.000, 0.040, S precision 0.939, ROUGE-L 0.2745, BERTScore 0.8783.
  - Viterbi: macro F1 0.4510, recall 0.643, 0.333, 0.040, S precision 0.983, ROUGE-L 0.2746, BERTScore 0.8779.
  - Vote: macro F1 0.4654, recall 0.786, 0.238, 0.120, S precision 0.989, ROUGE-L 0.2791, BERTScore 0.8787.
- Routing improves over greedy on both test sets. On `test_sum` both structured routers get O, A and P recall above 0.30. On `test_chat` P recall stays low for both, and A recall is 0.333 for Viterbi and 0.238 for the vote. ROUGE-L moves by at most 0.0046 against greedy.

## T12 Results writeup

- Added `scripts/build_results.py`, which writes `results/RESULTS.md` from the metrics files only and marks any missing run pending. It replaces the spring tables: beam was not rerun, so it is left out, and the spring classifier comparison and error tables are replaced by pointers to `ABLATION.md` and `ERRORS.md`.
- pytest: 97 passed.
