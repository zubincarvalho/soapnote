# CLAUDE.md

## Project

CS221 Autumn 2026 project: automated SOAP note generation from doctor-patient conversations on MTS-Dialog. Author: Zubin Carvalho.

The pipeline has three parts:

1. Stage 1 classifier gives each utterance a distribution over S, O, A, P and none.
2. A router assigns every utterance to one of S, O, A or P.
3. Stage 2 FLAN-T5-base writes each section from the utterances routed to it.

The data loading, alignment, classifiers, generator, greedy and beam routers and evaluation code came from Zubin's Spring 2026 project. They are already in this repo and work. **This quarter's new contribution is a structured router that replaces beam search.** It is the focus of all new work. The progress report is in `docs/progress_report.tex`; read it before starting.

## Hard rules

1. **Never invent or estimate a number.** Every number in a results file, table, commit message or doc must come from a run you executed in this repo. If something has not been run, write `pending`.
2. **Do not touch the MEDIQA test sets** (`test_chat`, `test_sum`) until Zubin says to run the final evaluation. Tune only on `validation`.
3. **Do not change Stage 1, Stage 2 or the alignment code** unless a task in `TASKS.md` says so. Spring results must stay reproducible.
4. Keep the existing greedy and beam routers. They are baselines.
5. Keep code simple and readable. Small functions, type hints, docstrings, no clever optimizations.
6. After each task, run `pytest`, mark the task done in `TASKS.md`, and append what you did and what you measured to `DEVLOG.md`.
7. Writing style for docs and results: concise, no em dashes, avoid parentheses in prose.

## Known data facts, verified from the code

These come from reading `src/data/alignment.py`, `src/data/loader.py` and `src/config.py`. They contradict parts of the progress report, and the new router has to work with them.

- **Each MTS-Dialog example has exactly one gold section.** `RawExample.soap_section` comes from the example's clinical header through `HEADER_TO_SOAP` in `src/config.py`. `assign_utterance_labels` gives every aligned utterance that same section and labels everything else `none`. So within one dialogue, all gold labels are a single section or `none`.
- **The Subjective skew comes from the header distribution, not the alignment threshold.** Most headers, such as GENHX, ROS, PASTMEDICALHX and MEDICATIONS, map to S. `entity_span_overlap` returns 1.0 on any shared content token, so the 0.5 Jaccard threshold has no real effect.
- Consequences for the new router:
  - Learned transitions will be almost entirely self-transitions. That is expected and useful: it makes the router pool evidence across the whole dialogue instead of deciding each utterance alone.
  - The coverage bonus μ rewards using more sections, which works against single-section gold labels. Keep it in the code and the sweep, but include μ = 0. Report honestly if μ = 0 wins.
  - The upper limit of an infinitely sticky transition model is a **dialogue-level vote**: sum the log-probabilities per section over all utterances and assign every utterance the winning section. Implement it as an extra ablation.

Task T1 audits these facts and writes the real counts to `results/audit/`. If the audit contradicts this section, stop and tell Zubin before continuing.

## Existing layout

```
src/config.py                 paths, CONFIG hyperparameters, HEADER_TO_SOAP, SOAP_SECTIONS
src/data/loader.py            RawExample, Utterance(speaker, text, label), ProcessedExample
src/data/alignment.py         per-utterance gold labels
src/data/preprocessing.py     load_cached(split), context_text(...)
src/classifiers/tfidf_lr.py   TfidfLRClassifier, saved at results/classifiers/tfidf_lr.pkl
src/classifiers/biobert.py    BioBERTClassifier, weights not in git
src/generation/flan_t5.py     FlanT5Generator, weights not in git, retrain with scripts/train_generator.py
src/search/beam_routing.py    soap_probs, greedy_route, beam_route, assemble_sections
src/pipeline.py               run_example / run_pipeline with search in {greedy, beam}
src/evaluation/               rouge.py, bertscore.py, section_accuracy.py
scripts/                      download_data, preprocess, train_*, run_pipeline, tune_routing, evaluate
tests/                        pytest suite
results/RESULTS.md            spring results, the baseline numbers for this quarter
```

`soap_probs` drops the `none` label and renormalizes over S, O, A and P. The new router consumes the same per-utterance dicts.

## New component: structured router

New file `src/search/structured_routing.py`. Spans are utterances $s_1..s_m$ with speakers $r_i$. An assignment is $a_i \in \{S,O,A,P\}$.

Objective:

```
score(a) = sum_i [ log p~(a_i | s_i) + log T(a_i | a_{i-1}, r_i) ] + mu * |C(a)|
```

- **Prior correction:** `p~(k|s) ∝ p(k|s) / pi_k^alpha`, renormalized over S, O, A and P. `pi_k` is the training frequency of section k among non-`none` utterance labels, with add-one smoothing. `alpha` is in [0, 1].
- **Transitions:** `T(cur | prev, speaker)`, with `prev` including a `START` state. Estimate from training dialogues using consecutive pairs of non-`none` gold labels within each dialogue, skipping `none` utterances. Condition on the speaker of the current utterance. Use add-one smoothing.
- **Coverage:** `C(a)` is the set of O, A and P sections used at least once. Add `mu * |C(a)|` once, at the end.
- **Decoding:** exact Viterbi over augmented states `(section, covered_subset_of_OAP)`, which gives 4 × 8 = 32 states. Add the coverage bonus when picking the best final state. Back-pointers recover the assignment.
- **Dialogue-level vote:** `vote_route(probs, alpha)` picks `argmax_k sum_i log p~(k|s_i)` and assigns it to every span.

Suggested API:

```python
@dataclass
class RoutingModel:
    priors: dict[str, float]                               # pi_k
    transitions: dict[str, dict[str, dict[str, float]]]    # speaker -> prev -> cur -> prob

def fit_routing_model(examples: list[ProcessedExample]) -> RoutingModel: ...
def correct_priors(probs: list[dict[str, float]], priors: dict[str, float], alpha: float) -> list[dict[str, float]]: ...
def viterbi_route(probs, speakers, model, alpha=0.0, mu=0.0, use_transitions=True) -> list[str]: ...
def vote_route(probs, model, alpha=0.0) -> list[str]: ...
```

Save the fitted model as JSON at `results/routing/routing_model.json` so it can be inspected.

Wire it into `src/pipeline.py` as `search="viterbi"` and `search="vote"`, and add both to the `--search` choices in `scripts/run_pipeline.py`. Add `ROUTING_ALPHA` and `ROUTING_MU` defaults to `CONFIG`.

## Evaluation

- Routing metrics need only the TF-IDF classifier, which is committed, so the ablations do not need FLAN-T5.
- Add per-section **precision** and **macro F1** over S, O, A and P to `src/evaluation/section_accuracy.py`, keeping the existing functions. Gold `none` utterances stay excluded.
- ROUGE-L and BERTScore need the generator. Retrain it with `scripts/train_generator.py` only when Zubin asks, since it takes about 2 hours.

## Success criteria from the progress report

Measured against greedy on `validation`:

- macro F1 over S, O, A and P improves
- recall for each of O, A and P rises above 0.30, up from 0.143, 0.100 and 0.059
- S precision drops by no more than 0.05
- overall ROUGE-L stays at or above 0.278

Report whether each criterion was met. Do not tune toward the criteria on held-out data.

## Commands

```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/preprocess.py
pytest
python scripts/tune_structured_routing.py --model tfidf     # new
python scripts/run_pipeline.py --search viterbi --model tfidf --split validation
python scripts/evaluate.py --predictions results/pipeline/validation_tfidf_viterbi_predictions.json --split validation
```
