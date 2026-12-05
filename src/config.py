"""Central configuration: paths, hyperparameters, model names, and the
MTS-Dialog clinical-header to SOAP-section mapping. No magic numbers elsewhere."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Some ops used by FLAN-T5 generation (for example aten::isin) lack MPS kernels
# in current torch. Fall back to CPU for those ops only; the rest stays on MPS.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
ROUTING_MODEL_PATH: Path = RESULTS_DIR / "routing" / "routing_model.json"

# --- Dataset ---------------------------------------------------------------
# Official MTS-Dialog CSVs (abachaa/MTS-Dialog, Main-Dataset).
MTS_BASE_URL: str = (
    "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset"
)
SPLIT_FILES: dict[str, str] = {
    "train": "MTS-Dialog-TrainingSet.csv",
    "validation": "MTS-Dialog-ValidationSet.csv",
    "test_chat": "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv",
    "test_sum": "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv",
}

# --- SOAP sections ---------------------------------------------------------
SOAP_SECTIONS: tuple[str, ...] = ("S", "O", "A", "P")
# 'none' is a fifth classifier label for utterances that align to no section.
CLASSIFIER_LABELS: tuple[str, ...] = ("S", "O", "A", "P", "none")
SECTION_NAMES: dict[str, str] = {
    "S": "Subjective",
    "O": "Objective",
    "A": "Assessment",
    "P": "Plan",
}

# MTS-Dialog uses a clinical-section taxonomy, not S/O/A/P labels. This maps
# each clinical header to its SOAP bucket. Patient-reported history is
# Subjective; exam/labs/imaging are Objective; impressions are Assessment;
# disposition and follow-up are Plan. Headers absent here map to 'none'.
HEADER_TO_SOAP: dict[str, str] = {
    "CC": "S",
    "GENHX": "S",
    "HPI": "S",
    "PASTMEDICALHX": "S",
    "PASTSURGICAL": "S",
    "FAM/SOCHX": "S",
    "ROS": "S",
    "ALLERGY": "S",
    "MEDICATIONS": "S",
    "IMMUNIZATIONS": "S",
    "GYNHX": "S",
    "OTHER_HISTORY": "S",
    "EXAM": "O",
    "VITALS": "O",
    "LABS": "O",
    "IMAGING": "O",
    "PROCEDURES": "O",
    "ASSESSMENT": "A",
    "DIAGNOSIS": "A",
    "IMPRESSION": "A",
    "PLAN": "P",
    "DISPOSITION": "P",
    "EDCOURSE": "P",
    "INSTRUCTIONS": "P",
}

# Header patterns used to parse model-generated notes back into S/O/A/P.
# Order matters only for display; matching is case-insensitive.
SECTION_HEADER_PATTERNS: dict[str, tuple[str, ...]] = {
    "S": ("subjective", "s"),
    "O": ("objective", "o"),
    "A": ("assessment", "a"),
    "P": ("plan", "p"),
}


@dataclass(frozen=True)
class Config:
    """Hyperparameters for preprocessing, classifiers, generation, and search."""

    # Reproducibility
    seed: int = 42

    # Preprocessing / alignment
    jaccard_threshold: float = 0.5
    context_window: int = 2  # symmetric utterance window for classifiers

    # TF-IDF + logistic regression
    tfidf_max_features: int = 20000
    tfidf_ngram_max: int = 2
    lr_max_iter: int = 1000
    lr_C: float = 4.0

    # BioBERT classifier
    biobert_model: str = "dmis-lab/biobert-base-cased-v1.1"
    biobert_max_length: int = 128
    biobert_epochs: int = 3
    biobert_batch_size: int = 16
    biobert_lr: float = 2e-5

    # FLAN-T5 generator
    flan_model: str = "google/flan-t5-base"
    flan_max_source_length: int = 512
    flan_max_target_length: int = 256
    flan_epochs: int = 3
    flan_batch_size: int = 4
    flan_lr: float = 5e-5

    # Beam-search routing
    beam_width: int = 4
    coherence_lambda: float = 0.5

    # Structured routing: prior-correction exponent alpha in [0, 1] and coverage
    # bonus mu. Best full Viterbi config for TF-IDF by validation macro F1 in
    # results/routing/sweep_tfidf.json, from scripts/tune_structured_routing.py.
    routing_alpha: float = 0.5
    routing_mu: float = 2.0
    routing_use_transitions: bool = True

    # Baseline
    gpt_model: str = "gpt-4o-mini"
    gpt_temperature: float = 0.0

    # Artifact paths (resolved lazily off RESULTS_DIR)
    results_dir: Path = field(default=RESULTS_DIR)


CONFIG = Config()


def set_seed(seed: int = CONFIG.seed) -> None:
    """Seed random, numpy, and torch (if installed) for reproducibility."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device() -> str:
    """Return the preferred torch device string: mps, then cuda, then cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
