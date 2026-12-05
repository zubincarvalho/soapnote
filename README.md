# Automated SOAP Note Generation

Convert doctor-patient conversation transcripts from MTS-Dialog into structured
four-section SOAP notes (Subjective, Objective, Assessment, Plan). The system is a
two-stage pipeline with a search-based router:

1. Stage 1 classifies each utterance into a SOAP section (TF-IDF + logistic
   regression, or fine-tuned BioBERT).
2. A beam search routes utterances to sections using classifier probabilities and
   a FLAN-T5 coherence term.
3. Stage 2 generates each section's note text with fine-tuned FLAN-T5-base.

A zero-shot GPT-4o-mini prompt is the baseline.

## Install

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Hardware: defaults to Apple Silicon MPS, then CUDA, then CPU.

## Download data

```bash
python scripts/download_data.py    # MTS-Dialog CSVs into data/raw/
python scripts/preprocess.py       # normalize, align labels, cache to data/processed/
```

MTS-Dialog uses a clinical-section taxonomy (GENHX, ROS, ASSESSMENT, ...). Each
header is mapped to a SOAP bucket in `src/config.py` (`HEADER_TO_SOAP`). Per-utterance
labels come from a 0.5 Jaccard overlap between note entity spans and dialogue spans.

### Note on label distribution

Each MTS-Dialog row pairs one dialogue snippet with a single clinical section, not
a full four-section note. After mapping headers to SOAP buckets, the realized
per-utterance distribution is roughly 48% Subjective and 50% none, with Objective,
Assessment, and Plan sparse. The design report's 45/25/18/12 token shares assume
full four-section targets per encounter. The Subjective share matches; O, A, and P do
not reach 12/18/25 on this data because the dataset is structured one section per
example. This is a property of MTS-Dialog, not a preprocessing defect.

## Run the baseline

```bash
export OPENAI_API_KEY=...
python scripts/run_baseline.py --split validation
python scripts/evaluate.py --predictions results/baseline/validation_predictions.json --split validation
```

## Train models

```bash
python scripts/train_classifier.py --model tfidf
python scripts/train_classifier.py --model biobert
python scripts/train_generator.py
```

Generator fine-tuning targets under 2 hours on Apple Silicon and under 1 hour on a
single GPU.

## Run the full pipeline

```bash
python scripts/run_pipeline.py --search beam  --model tfidf --split validation
python scripts/run_pipeline.py --search greedy --model tfidf --split validation   # ablation
python scripts/evaluate.py --predictions results/pipeline/validation_tfidf_beam_predictions.json --split validation
```

## Tune routing (lambda, K)

```bash
python scripts/tune_routing.py --model tfidf --limit 20   # routing-accuracy sweep, no generation
```

Sweeps the coherence weight lambda and beam width K over a stratified validation
subset and writes results/pipeline/routing_tuning_tfidf.json. Consolidated metrics
and the beam-vs-greedy ablation are in `results/RESULTS.md`.

## Reproduce reported numbers

Seeds are fixed in `src/config.py` (`seed=42`) and set in every training script.
Run the baseline, train both classifiers and the generator, then run the pipeline in
both `beam` and `greedy` modes and evaluate each. Metrics are written next to each
predictions file. Beam search with `lambda=0.5` and beam width `K=4` is the default;
both are configurable in `src/config.py`.

## Web demo

A local single-page workspace for drafting a SOAP note from an encounter. Stdlib
server, no extra dependencies. It loads the trained TF-IDF classifier and FLAN-T5
generator, so train those first.

```bash
python web/app.py --port 8000
# open http://127.0.0.1:8000
```

Models load in a background thread; the status dot turns green when ready. The
front-end is in `web/static/` (`index.html`, `styles.css`, `app.js`). Each SOAP
section is grounded in the relevant intake fields: Subjective from the encounter
notes, Objective from the vitals field, Assessment and Plan from the full encounter.

The Router control picks how each utterance is assigned a section: Greedy, Viterbi
or Vote. Viterbi is the default and uses `routing_alpha`, `routing_mu` and
`routing_use_transitions` from `CONFIG` and the model in
`results/routing/routing_model.json`. The Routing panel under the note lists every
utterance with its section. Start with a different default router with
`python web/app.py --router vote`.

### Static deploy (Vercel)

The front-end deploys as a static site with no backend. When no inference server is
reachable it runs in sample mode, drafting illustrative notes from `samples.js`
instead of the model.

```bash
cd web/static && vercel --prod
```

`config.js` holds `SOAP_API_BASE`. Leave it empty for sample mode. To wire the real
model later (Modal, a tunnel, etc.), set it to the backend base URL and redeploy;
the UI then calls `<base>/api/generate` and shows live model status. No other change.

## Metrics

- ROUGE-L F1 (primary), overall and per section
- BERTScore F1 (secondary)
- Section-level routing accuracy

## Tests

```bash
python -m pytest tests/ -q
```

Tests use lightweight stubs and the TF-IDF model only, so they run without model
downloads in under 30 seconds.
