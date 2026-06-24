"""Normalize dialogues into utterances, tokenize for the classifier, parse
generated notes back into SOAP sections, and cache processed splits to disk.

Side effects: writes/reads JSONL caches under data/processed/.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.config import PROCESSED_DIR, SECTION_HEADER_PATTERNS, SOAP_SECTIONS
from src.data.alignment import assign_utterance_labels
from src.data.loader import ProcessedExample, RawExample, Utterance, load_split

logger = logging.getLogger(__name__)

# Matches a leading speaker tag, tolerating variants like "DR:", "Dr.", "PT:".
_SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z .]*?)\s*:\s*(.*)$")
_DOCTOR_ALIASES = {"doctor", "dr", "dr.", "physician", "doc", "clinician"}
_PATIENT_ALIASES = {"patient", "pt", "pt.", "client", "guest"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_speaker(raw_speaker: str) -> str:
    """Map a raw speaker tag to canonical 'Doctor' or 'Patient'.

    Unknown speakers default to 'Doctor' since clinician turns dominate framing.
    """
    key = raw_speaker.strip().lower()
    if key in _PATIENT_ALIASES:
        return "Patient"
    if key in _DOCTOR_ALIASES:
        return "Doctor"
    # Heuristic fallback on substring.
    if "patient" in key or key.startswith("pt"):
        return "Patient"
    return "Doctor"


def parse_dialogue(dialogue: str) -> list[Utterance]:
    """Split a raw dialogue string into Utterances with normalized speakers.

    Lines without a speaker tag are appended to the previous utterance's text.
    """
    utterances: list[Utterance] = []
    for line in dialogue.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _SPEAKER_RE.match(line)
        if match and match.group(1).strip().lower().split(".")[0] in (
            _DOCTOR_ALIASES | _PATIENT_ALIASES | {"doctor", "patient"}
        ):
            speaker = normalize_speaker(match.group(1))
            utterances.append(Utterance(speaker=speaker, text=match.group(2).strip()))
        elif utterances:
            utterances[-1].text = f"{utterances[-1].text} {line}".strip()
        else:
            utterances.append(Utterance(speaker="Doctor", text=line))
    return [u for u in utterances if u.text]


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize text into alphanumeric tokens for the classifier."""
    return _TOKEN_RE.findall(text.lower())


def context_text(utterances: list[Utterance], index: int, window: int) -> str:
    """Return the target utterance plus a symmetric window of neighbors as text.

    Used as the classifier input so each prediction sees local dialogue context.
    """
    lo = max(0, index - window)
    hi = min(len(utterances), index + window + 1)
    parts = [f"{utterances[j].speaker}: {utterances[j].text}" for j in range(lo, hi)]
    return " ".join(parts)


def split_note_into_sections(note: str) -> dict[str, str]:
    """Parse a note containing S/O/A/P headers into a section dict.

    Handles header variants ("S:", "Subjective:", "SUBJECTIVE"). Text before any
    recognized header is ignored. Missing sections yield empty strings.
    """
    sections: dict[str, str] = {s: "" for s in SOAP_SECTIONS}
    # Build an alias -> canonical lookup.
    alias_to_section: dict[str, str] = {}
    for section, aliases in SECTION_HEADER_PATTERNS.items():
        for alias in aliases:
            alias_to_section[alias] = section

    current: str | None = None
    for line in note.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        header_match = re.match(r"^\s*([A-Za-z]+)\s*[:\-]\s*(.*)$", stripped)
        matched = False
        if header_match:
            candidate = header_match.group(1).lower()
            if candidate in alias_to_section:
                current = alias_to_section[candidate]
                rest = header_match.group(2).strip()
                if rest:
                    sections[current] += (" " if sections[current] else "") + rest
                matched = True
        if not matched and current is not None:
            sections[current] += (" " if sections[current] else "") + stripped
    return sections


def preprocess_split(split: str, threshold: float | None = None) -> list[ProcessedExample]:
    """Parse, tokenize, and assign per-utterance SOAP labels for one split.

    Returns ProcessedExamples. Does not write to disk; see cache_split.
    """
    raw: list[RawExample] = load_split(split)
    processed: list[ProcessedExample] = []
    for ex in raw:
        utterances = parse_dialogue(ex.dialogue)
        assign_utterance_labels(utterances, ex.soap_section, ex.section_text, threshold)
        processed.append(
            ProcessedExample(
                id=ex.id,
                soap_section=ex.soap_section,
                section_header=ex.section_header,
                section_text=ex.section_text,
                utterances=utterances,
            )
        )
    logger.info("preprocessed %d examples for split '%s'", len(processed), split)
    return processed


def _cache_path(split: str) -> Path:
    return PROCESSED_DIR / f"{split}.jsonl"


def cache_split(split: str, threshold: float | None = None) -> Path:
    """Preprocess one split and write it as JSONL to data/processed. Returns path."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed = preprocess_split(split, threshold)
    path = _cache_path(split)
    with path.open("w", encoding="utf-8") as f:
        for ex in processed:
            f.write(
                json.dumps(
                    {
                        "id": ex.id,
                        "soap_section": ex.soap_section,
                        "section_header": ex.section_header,
                        "section_text": ex.section_text,
                        "utterances": [
                            {"speaker": u.speaker, "text": u.text, "label": u.label}
                            for u in ex.utterances
                        ],
                    }
                )
                + "\n"
            )
    logger.info("cached split '%s' to %s", split, path)
    return path


def load_cached(split: str) -> list[ProcessedExample]:
    """Load a cached processed split from disk, preprocessing it first if absent."""
    path = _cache_path(split)
    if not path.exists():
        logger.info("cache miss for '%s'; preprocessing now", split)
        cache_split(split)
    examples: list[ProcessedExample] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            examples.append(
                ProcessedExample(
                    id=d["id"],
                    soap_section=d["soap_section"],
                    section_header=d["section_header"],
                    section_text=d["section_text"],
                    utterances=[
                        Utterance(speaker=u["speaker"], text=u["text"], label=u["label"])
                        for u in d["utterances"]
                    ],
                )
            )
    return examples


def build_classifier_examples(
    examples: list[ProcessedExample], window: int | None = None
) -> tuple[list[str], list[str]]:
    """Flatten examples into (context_text, label) pairs for the classifiers.

    Each utterance becomes one training instance whose text is the utterance plus
    a symmetric window of neighbors. Returns parallel text and label lists.
    """
    from src.config import CONFIG

    win = CONFIG.context_window if window is None else window
    texts: list[str] = []
    labels: list[str] = []
    for ex in examples:
        for i in range(len(ex.utterances)):
            texts.append(context_text(ex.utterances, i, win))
            labels.append(ex.utterances[i].label)
    return texts, labels


def reference_sections(example: ProcessedExample) -> dict[str, str]:
    """Build the gold SOAP-section dict for an example.

    Only the example's own SOAP bucket is populated; other sections are empty,
    reflecting that each MTS-Dialog snippet covers a single section.
    """
    sections = {s: "" for s in SOAP_SECTIONS}
    if example.soap_section in sections:
        sections[example.soap_section] = example.section_text
    return sections
