"""Load raw MTS-Dialog CSV splits into typed example records.

Each MTS-Dialog row is a dialogue snippet paired with one clinical section.
This module reads the CSVs and maps each clinical section_header to its SOAP
bucket via config.HEADER_TO_SOAP. It does not normalize or tokenize; see
preprocessing.py.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.config import HEADER_TO_SOAP, RAW_DIR, SPLIT_FILES

logger = logging.getLogger(__name__)


@dataclass
class RawExample:
    """One MTS-Dialog row mapped to its SOAP bucket.

    Fields: id, the original clinical header, the SOAP section ('S'/'O'/'A'/'P'
    or 'none'), the reference section text, and the raw dialogue string.
    """

    id: str
    section_header: str
    soap_section: str
    section_text: str
    dialogue: str


@dataclass
class Utterance:
    """A single dialogue turn with a normalized speaker label and text."""

    speaker: str  # 'Doctor' or 'Patient'
    text: str
    label: str = "none"  # SOAP label assigned during alignment


@dataclass
class ProcessedExample:
    """A preprocessed example ready for the classifier and generator pipelines."""

    id: str
    soap_section: str
    section_header: str
    section_text: str
    utterances: list[Utterance] = field(default_factory=list)


def _csv_path(split: str) -> Path:
    if split not in SPLIT_FILES:
        raise KeyError(f"unknown split '{split}'; choices: {list(SPLIT_FILES)}")
    return RAW_DIR / SPLIT_FILES[split]


def load_split(split: str) -> list[RawExample]:
    """Load one split ('train'|'validation'|'test_chat'|'test_sum') from data/raw.

    Returns a list of RawExample. Raises FileNotFoundError if the CSV is absent.
    """
    path = _csv_path(split)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    examples: list[RawExample] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            header = (row.get("section_header") or "").strip()
            examples.append(
                RawExample(
                    id=str(row.get("ID", "")).strip(),
                    section_header=header,
                    soap_section=HEADER_TO_SOAP.get(header.upper(), "none"),
                    section_text=(row.get("section_text") or "").strip(),
                    dialogue=(row.get("dialogue") or "").strip(),
                )
            )
    logger.info("loaded %d examples from split '%s'", len(examples), split)
    return examples
