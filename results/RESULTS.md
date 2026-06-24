# Results

All numbers are on the MTS-Dialog validation split (100 dialogues) unless noted.
Seeds fixed at 42. Generator is FLAN-T5-base fine-tuned 3 epochs (final train loss
2.0012). Classifiers are TF-IDF + logistic regression and fine-tuned BioBERT.

## Pipeline metrics (validation, 100 dialogues)

| Classifier | Search | ROUGE-L | BERTScore F1 | Section acc |
|------------|--------|---------|--------------|-------------|
| tfidf      | greedy | 0.2784  | 0.8831       | 0.8957      |
| tfidf      | beam   | 0.2785  | 0.8829       | 0.8982      |
| biobert    | greedy | 0.2783  | 0.8831       | 0.8906      |
| biobert    | beam   | 0.2784  | 0.8831       | 0.8880      |

Per-section ROUGE-L (tfidf beam): S 0.2804, O 0.0081, A 0.0372, P 0.0045.
Per-section routing recall (tfidf beam): S 1.000, O 0.143, A 0.100, P 0.059.

## Classifier comparison

Standalone validation section accuracy (predict includes the 'none' label):
TF-IDF + LR 0.896, BioBERT 0.723. BioBERT predicts 'none' for many Subjective
entities and never fires on O/A/P, so it underperforms the linear model on this
imbalanced short-text task. Inside the pipeline the 'none' mass is dropped and
renormalized over S/O/A/P, so both classifiers converge to near-identical pipeline
scores. TF-IDF is the stronger and cheaper Stage 1 router here.

## Search ablation (beam vs greedy)

Beam search with coherence scoring produces routing assignments identical to greedy
on this data. A lambda sweep over a stratified 20-dialogue subset (17 of them
Objective/Assessment/Plan) shows no change at any setting:

| Config            | overall | S     | O     | A     | P     |
|-------------------|---------|-------|-------|-------|-------|
| greedy            | 0.3939  | 1.000 | 0.143 | 0.100 | 0.059 |
| beam K=4 lambda=0 | 0.3939  | 1.000 | 0.143 | 0.100 | 0.059 |
| beam K=4 lambda=0.5 | 0.3939 | 1.000 | 0.143 | 0.100 | 0.059 |
| beam K=4 lambda=2.0 | 0.3939 | 1.000 | 0.143 | 0.100 | 0.059 |

Cause: entity utterances are about 95% Subjective and the classifier is highly
confident, so the coherence term never overcomes the classifier log-probability and
no argmax flips. The search component does not help on MTS-Dialog under the 0.5
Jaccard alignment. This is a property of the data, not a bug in the router.

## Error analysis

Entity routing accuracy by dialogue length (tfidf beam, per-dialogue mean over the
86 validation dialogues that contain entities):

| Utterances | Mean acc | Dialogues |
|------------|----------|-----------|
| 1-5        | 0.861    | 36        |
| 6-10       | 0.731    | 26        |
| 11-20      | 0.900    | 20        |
| 21+        | 1.000    | 4         |

The Assessment, Objective, and Plan sections are the weakest, as predicted in the
design report. They require multi-utterance reasoning and are sparse after entity
alignment, so both routing recall and per-section ROUGE-L stay near zero.

## Baseline (pending)

The zero-shot GPT-4o-mini baseline has not been run because OPENAI_API_KEY is not
set in this environment. Once a key is available, run on a 20-dialogue limit:

    python scripts/run_baseline.py --split validation --limit 20
    python scripts/evaluate.py --predictions results/baseline/validation_predictions.json --split validation

Expected from the design report: ROUGE-L about 0.28, BERTScore F1 about 0.84,
section accuracy about 0.61.

## Reproduce

    python scripts/train_classifier.py --model tfidf
    python scripts/train_classifier.py --model biobert
    python scripts/train_generator.py
    python scripts/run_pipeline.py --search greedy --model tfidf --split validation
    python scripts/run_pipeline.py --search beam   --model tfidf --split validation
    python scripts/evaluate.py --predictions results/pipeline/validation_tfidf_beam_predictions.json --split validation
    python scripts/tune_routing.py --model tfidf --limit 20
