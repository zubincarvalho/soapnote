# CLAUDE.md

## Project: Automated SOAP Note Generation from Doctor-Patient Conversations

This is a Stanford CS221 project that builds a system to convert doctor-patient conversation transcripts into structured four-section SOAP notes (Subjective, Objective, Assessment, Plan). The implementation must align with the project's progress report. All design decisions below come from that report and from TA feedback. Do not silently deviate.

---

## 1. Goal and Scope

**Input:** Plain-text dialogue transcripts with Doctor/Patient speaker labels from the MTS-Dialog dataset.

**Output:** Structured four-section SOAP notes.

**Scope:** Outpatient primary care encounters only. The dataset is fixed (MTS-Dialog) and public. No real PHI is involved.

**Success criteria:**
- Beat the zero-shot GPT-4o-mini baseline on ROUGE-L by at least 0.05
- Beat the baseline on section-level routing accuracy by at least 0.10
- Match or exceed published MTS-Dialog baselines (ROUGE-L 0.38 to 0.42 range)
- Approach the MEDIQA-Chat 2023 top-system ROUGE-L of approximately 0.45

---

## 2. Architecture

The system is a two-stage pipeline with a search-based routing component. This structure mirrors the progress report exactly. Do not collapse the stages into a single end-to-end model.

### Stage 1: Utterance-Level Section Classification
- **Input:** sequence of utterances $u_1, \ldots, u_n$ with speaker labels
- **Output:** per-utterance label $y_i \in \{S, O, A, P, \text{none}\}$
- **Two classifier variants to compare:**
  1. Logistic regression over TF-IDF features (fast, interpretable)
  2. BioBERT encoder + linear classification head, fine-tuned end-to-end
- Both produce $p(y_i \mid u_i, \text{context})$ where context is a symmetric window of neighboring utterances. Default window size 2 on each side.

### Stage 2: Section-Level Generation
- For each section, concatenate all utterances assigned to that section
- Feed into FLAN-T5-base (250M parameters) with input format `[SECTION=S] u_i u_j ...`
- Fine-tune on MTS-Dialog training pairs
- Optimizer: AdamW, learning rate 5e-5
- Loss: cross-entropy
- Training should complete in under 2 hours on Apple Silicon (PyTorch MPS) or under 1 hour on a single GPU

### Search-Based Routing (key component, do not skip)
The TA specifically flagged that this component needed concrete definition. Implement it exactly as specified.

Let dialogue be segmented into spans $s_1, \ldots, s_m$ (one utterance per span). An assignment $a: \{1, \ldots, m\} \to \{S, O, A, P\}$ maps each span to a section. Score:

$$
\text{score}(a) = \sum_{i=1}^{m} \log p(a_i \mid s_i) + \lambda \cdot \text{coh}(a)
$$

The coherence term is the average per-token log-likelihood of the assembled section text under fine-tuned FLAN-T5:

$$
\text{coh}(a) = \frac{1}{4} \sum_{k \in \{S,O,A,P\}} \frac{1}{|T_k(a)|} \sum_{t \in T_k(a)} \log p_{\text{FLAN}}(t \mid t_{<t})
$$

**Implementation specifics:**
- Beam width $K = 4$ (configurable)
- Default $\lambda = 0.5$, tuned on validation set
- Beam search runs left to right over spans
- For efficiency, compute coherence incrementally rather than re-scoring the full assembly at each step
- Provide a `greedy` flag to disable beam search for ablation against the search component

---

## 3. Dataset: MTS-Dialog

- **Source:** Ben Abacha et al., EACL 2023. Public on GitHub and HuggingFace.
- **Size:** 1,700 dialogue and note pairs total
- **Splits:**
  - Train: 1,201 pairs
  - Validation: 100 pairs
  - Test: two sets of 200 pairs each (MEDIQA-Chat 2023 and MEDIQA-Sum 2023)
- **Properties:** synthetic, fully de-identified, no access approval needed

### Preprocessing requirements
1. Normalize speaker tags to canonical `Doctor:` and `Patient:` prefixes
2. Split concatenated notes into four canonical sections using header patterns (handle variants like "S:", "Subjective:", "SUBJECTIVE")
3. Lowercase and tokenize utterances for the classifier pipeline. Keep a separate untokenized copy for the generator.
4. Construct per-utterance section labels by aligning entity mentions in the note back to dialogue spans via token overlap with a 0.5 Jaccard threshold
5. Cache preprocessed splits to disk so the pipeline does not re-process on every run

### Class distribution to expect (approximate token shares)
- Subjective: 45%
- Plan: 25%
- Assessment: 18%
- Objective: 12%

Roughly 8% of training notes contain only two or three populated sections (typically omit Objective when no vitals are taken). Handle missing sections gracefully.

---

## 4. Baseline (Updated per TA Feedback)

**Do not implement a regex-based baseline.** The TA flagged that a lightweight prompted LLM gives a stronger and more realistic floor. Implement:

**Zero-shot GPT-4o-mini baseline:**
- Single prompt per dialogue
- Prompt template: `"Given the following doctor-patient conversation, produce a SOAP note with four sections labeled S, O, A, P. Do not invent clinical content not present in the dialogue. Conversation: {dialogue}"`
- No fine-tuning, no in-context examples (zero-shot)
- Parse output by section header
- Expected performance: ROUGE-L around 0.28, BERTScore F1 around 0.84, section accuracy around 0.61

---

## 5. Evaluation

### Metrics
1. **ROUGE-L (primary):** longest common subsequence F1, $\beta = 1$. Use this for direct comparison to MEDIQA-Chat 2023 published baselines.
2. **BERTScore F1 (secondary):** captures semantic equivalence. Important for clinical synonyms like "unilateral cephalgia" vs "left-sided headache".
3. **Section-level routing accuracy:** fraction of extracted clinical entities placed in the correct SOAP section relative to the reference.

### Qualitative evaluation
- Manual spot-check on 20 generated notes for hallucinated facts and section mismatches
- Optionally use a lightweight GPT model as an automated judge for hallucination and section-mismatch errors. Run alongside manual review, not as a replacement.

### Per-section breakdown
Report all metrics broken down by SOAP section. The Assessment section is expected to be the weakest because it requires multi-utterance reasoning. Track this gap explicitly.

---

## 6. File Structure

Create the project with this layout. Do not invent extra directories.

```
soap_notes/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                    # MTS-Dialog downloads (gitignored)
│   ├── processed/              # Preprocessed splits, cached
│   └── README.md               # How to obtain and place the data
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, hyperparameters, model names
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py           # Load raw MTS-Dialog
│   │   ├── preprocessing.py    # Normalize, split, tokenize
│   │   └── alignment.py        # Per-utterance section labels via Jaccard
│   ├── baselines/
│   │   ├── __init__.py
│   │   └── gpt_zeroshot.py     # Zero-shot GPT-4o-mini baseline
│   ├── classifiers/
│   │   ├── __init__.py
│   │   ├── tfidf_lr.py         # TF-IDF + logistic regression
│   │   └── biobert.py          # BioBERT + linear head
│   ├── generation/
│   │   ├── __init__.py
│   │   └── flan_t5.py          # FLAN-T5-base section generator
│   ├── search/
│   │   ├── __init__.py
│   │   └── beam_routing.py     # Beam search with coherence scoring
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── rouge.py
│   │   ├── bertscore.py
│   │   └── section_accuracy.py
│   └── pipeline.py             # End-to-end orchestration
├── scripts/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── run_baseline.py
│   ├── train_classifier.py     # Takes --model {tfidf,biobert}
│   ├── train_generator.py
│   ├── run_pipeline.py         # Takes --search {beam,greedy}
│   └── evaluate.py
├── notebooks/
│   └── error_analysis.ipynb
├── results/
│   ├── baseline/
│   ├── classifiers/
│   ├── generation/
│   └── pipeline/
└── tests/
    ├── test_preprocessing.py
    ├── test_classifiers.py
    ├── test_search.py
    └── test_evaluation.py
```

---

## 7. Implementation Phases

Build in this order. Do not start a later phase until the previous one runs end-to-end.

### Phase 1: Data and baseline (do this first)
1. `data/loader.py` and `data/preprocessing.py`: load MTS-Dialog, normalize, split, cache
2. `data/alignment.py`: per-utterance section labels via 0.5 Jaccard threshold
3. `evaluation/rouge.py`, `evaluation/bertscore.py`, `evaluation/section_accuracy.py`
4. `baselines/gpt_zeroshot.py`: zero-shot GPT-4o-mini baseline
5. `scripts/run_baseline.py` and `scripts/evaluate.py`
6. **Checkpoint:** baseline runs end-to-end on validation set and reports ROUGE-L, BERTScore, section accuracy

### Phase 2: Stage 1 classifiers
1. `classifiers/tfidf_lr.py`: TF-IDF + logistic regression
2. `classifiers/biobert.py`: BioBERT + linear head, fine-tuned
3. `scripts/train_classifier.py` with `--model {tfidf,biobert}` flag
4. **Checkpoint:** both classifiers train, save, and report section accuracy on validation

### Phase 3: Stage 2 generator
1. `generation/flan_t5.py`: FLAN-T5-base fine-tuning and inference
2. `scripts/train_generator.py`
3. **Checkpoint:** generator trains and produces section text from gold utterance assignments

### Phase 4: Search-based routing
1. `search/beam_routing.py`: beam search with coherence scoring as specified in Section 2
2. Integrate into `pipeline.py`
3. `scripts/run_pipeline.py` with `--search {beam,greedy}` flag
4. **Checkpoint:** full pipeline runs end-to-end; ablation against greedy routing produces results

### Phase 5: Analysis
1. Per-section metric breakdown
2. Error analysis stratified by section and dialogue length
3. Tune $\lambda$ and $K$ on validation
4. Optional: lightweight GPT judge for qualitative evaluation

---

## 8. Coding Conventions

- **Language:** Python 3.10+
- **Style:** PEP 8, type hints on all public functions
- **Dependency management:** `requirements.txt` with pinned versions
- **Configuration:** centralize in `src/config.py`. No magic numbers scattered across files.
- **Reproducibility:** set seeds for numpy, torch, and random in every training script
- **Logging:** use Python `logging` module, not print statements, in library code. Scripts may print summary stats.
- **Testing:** every src module gets a corresponding test in `tests/`. Tests should run in under 30 seconds total.
- **Hardware:** support Apple Silicon (MPS) and CUDA. Default to MPS if available, else CUDA, else CPU.
- **No premature optimization:** correctness first, profile second.

### Key libraries
- `torch`, `transformers`, `datasets`, `accelerate`
- `scikit-learn` for TF-IDF and logistic regression
- `rouge-score` and `bert-score` for evaluation
- `openai` for the GPT baseline
- `numpy`, `pandas` for general data handling

---

## 9. Writing and Documentation Style

- Concise, direct prose
- No em dashes (use commas or periods instead)
- No filler phrases ("it is worth noting that", "as you can see")
- No parentheses in prose unless clarifying a technical acronym on first use
- Function and module docstrings should be one to three lines and state inputs, outputs, and side effects only
- README should explain how to install, download data, run baseline, train models, and reproduce reported numbers. Nothing more.

---

## 10. Key Decisions to Honor (Non-Negotiable)

These came directly from the progress report and TA feedback. Do not change without explicit approval.

1. **Two-stage pipeline structure.** Do not replace with end-to-end fine-tuning.
2. **Zero-shot GPT-4o-mini as the baseline.** Not regex. Not few-shot. Not fine-tuned.
3. **Beam search with explicit coherence scoring** as defined in Section 2. The score function and the coherence definition are fixed.
4. **FLAN-T5-base** as the generator. Not T5-base, not BART. The 250M parameter FLAN-T5 specifically.
5. **TF-IDF + logistic regression vs BioBERT** as the two classifier variants. Compare both, do not skip one.
6. **MTS-Dialog as the only dataset.** No augmentation with private corpora.
7. **0.5 Jaccard threshold** for entity-to-section alignment in preprocessing.

---

## 11. References to Anchor Implementation

- Krishna K et al. 2021. Generating SOAP notes from doctor-patient conversations using modular summarization techniques. ACL 2021, pp. 4958-4972. The architectural inspiration for the two-stage pipeline.
- Ben Abacha A et al. 2023. An empirical study of clinical note generation from doctor-patient encounters. EACL 2023, pp. 2291-2302. The dataset paper.
- Ben Abacha A et al. 2023. Overview of the MEDIQA-Chat 2023 shared tasks. ClinicalNLP 2023. The benchmark to compare against.
- Raffel C et al. 2020. Exploring the limits of transfer learning with a unified text-to-text transformer. JMLR 21(140). The T5 paper.
- Lin CY. 2004. ROUGE: A package for automatic evaluation of summaries. ACL Workshop on Text Summarization.
- Zhang T et al. 2020. BERTScore: Evaluating text generation with BERT. ICLR 2020.

---

## 12. What to Ask About Before Acting

If any of these come up, stop and ask rather than guessing:
- Changes to the scoring function in beam search
- Switching the baseline model
- Adding datasets beyond MTS-Dialog
- Changing the four-section structure (e.g., adding subsections)
- Adding new evaluation metrics beyond the three specified

For everything else, proceed and report what you did.
