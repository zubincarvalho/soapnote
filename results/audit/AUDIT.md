# Label audit

Produced by `.venv/bin/python scripts/audit_labels.py` on the cached `train` and `validation` splits. Full numbers are in `label_audit.json`. Test splits were not read.

## Verdict

The audit confirms every item under "Known data facts" in CLAUDE.md. Nothing contradicts it.

## Examples per gold section

| Section | train | validation |
|---|---|---|
| S | 1080 / 1201 = 0.8993 | 83 / 100 = 0.8300 |
| O | 34 / 1201 = 0.0283 | 4 / 100 = 0.0400 |
| A | 53 / 1201 = 0.0441 | 5 / 100 = 0.0500 |
| P | 34 / 1201 = 0.0283 | 8 / 100 = 0.0800 |
| none | 0 / 1201 | 0 / 100 |

Every header in both splits maps to a SOAP section. The largest train headers are FAM/SOCHX 351, GENHX 282, PASTMEDICALHX 118 and CC 77, all S.

## One gold section per dialogue

| Distinct non-none labels | train | validation |
|---|---|---|
| 0 | 181 / 1201 = 0.1507 | 14 / 100 = 0.1400 |
| 1 | 1020 / 1201 = 0.8493 | 86 / 100 = 0.8600 |
| 2 or more | 0 / 1201 | 0 / 100 |

Dialogues whose non-none labels differ from the example's gold section: 0 in train, 0 in validation. A dialogue with 0 distinct labels has every utterance labeled `none`.

## Utterance labels

| | train | validation |
|---|---|---|
| none fraction | 5308 / 10735 = 0.4945 | 383 / 776 = 0.4936 |
| S share of non-none | 5189 / 5427 = 0.9561 | 349 / 393 = 0.8880 |
| O share of non-none | 60 / 5427 = 0.0111 | 7 / 393 = 0.0178 |
| A share of non-none | 112 / 5427 = 0.0206 | 20 / 393 = 0.0509 |
| P share of non-none | 66 / 5427 = 0.0122 | 17 / 393 = 0.0433 |

The S share of utterance labels is higher than the S share of examples, 0.9561 against 0.8993 in train, because S dialogues contribute more aligned utterances. The skew still starts with the header distribution.

## Alignment threshold

Recomputing `entity_span_overlap` with the current code gives only two values: 0.0 for 5308 train utterances and 1.0 for 5427. Validation gives 0.0 for 383 and 1.0 for 393. Thresholds 0.01, 0.25, 0.5, 0.75 and 1.0 all produce the same 5427 train and 393 validation non-none labels, so the 0.5 Jaccard threshold has no effect. The cached labels match the recomputation at 0.5 for all 10735 train and 776 validation utterances.

## Utterances per dialogue

| | train | validation |
|---|---|---|
| dialogues | 1201 | 100 |
| utterances | 10735 | 776 |
| min / median / max | 1 / 6 / 71 | 1 / 5.5 / 32 |
| mean | 8.938 | 7.76 |
| 1-5 | 504 | 50 |
| 6-10 | 382 | 26 |
| 11-20 | 213 | 20 |
| 21+ | 102 | 4 |

## Transitions between consecutive non-none labels

Keyed by the speaker of the current utterance. `none` utterances are skipped. Every non-START transition is a self-transition: 4407 / 4407 in train and 307 / 307 in validation.

Train, Doctor:

| prev \ cur | S | O | A | P |
|---|---|---|---|---|
| START | 566 | 29 | 41 | 24 |
| S | 2380 | 0 | 0 | 0 |
| O | 0 | 28 | 0 | 0 |
| A | 0 | 0 | 46 | 0 |
| P | 0 | 0 | 0 | 25 |

Train, Patient:

| prev \ cur | S | O | A | P |
|---|---|---|---|---|
| START | 348 | 2 | 8 | 2 |
| S | 1895 | 0 | 0 | 0 |
| O | 0 | 1 | 0 | 0 |
| A | 0 | 0 | 17 | 0 |
| P | 0 | 0 | 0 | 15 |

Validation counts are in `label_audit.json`. They show the same pattern.

## Consequences for the router

- Fitted transitions will be self-transitions plus add-one smoothing mass. Off-diagonal entries come only from smoothing.
- O, A and P each have under 120 non-none train utterances, so the priors used for correction are small: 60, 112 and 66 against 5189 for S.
- The dialogue-level vote is the right upper-limit ablation, since gold never mixes sections within a dialogue.
