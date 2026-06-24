"""Tests for dialogue parsing, tokenization, note splitting, and alignment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.alignment import assign_utterance_labels, jaccard
from src.data.loader import Utterance
from src.data.preprocessing import (
    context_text,
    normalize_speaker,
    parse_dialogue,
    split_note_into_sections,
    tokenize,
)


def test_normalize_speaker_variants():
    assert normalize_speaker("Doctor") == "Doctor"
    assert normalize_speaker("DR") == "Doctor"
    assert normalize_speaker("Patient") == "Patient"
    assert normalize_speaker("PT") == "Patient"


def test_parse_dialogue_basic():
    dialogue = "Doctor: How are you?\nPatient: My back hurts.\nDR: Since when?"
    utts = parse_dialogue(dialogue)
    assert len(utts) == 3
    assert utts[0].speaker == "Doctor"
    assert utts[1].speaker == "Patient"
    assert utts[1].text == "My back hurts."


def test_parse_dialogue_continuation_line():
    dialogue = "Patient: I fell\nand hurt my back."
    utts = parse_dialogue(dialogue)
    assert len(utts) == 1
    assert "hurt my back" in utts[0].text


def test_tokenize_lowercases():
    assert tokenize("Low BACK pain, 8 years!") == ["low", "back", "pain", "8", "years"]


def test_context_text_window():
    utts = [Utterance("Doctor", "a"), Utterance("Patient", "b"), Utterance("Doctor", "c")]
    ctx = context_text(utts, 1, window=1)
    assert "a" in ctx and "b" in ctx and "c" in ctx


def test_split_note_into_sections():
    note = "S: patient reports cough.\nO: temp 99.\nA: viral URI.\nP: rest and fluids."
    sections = split_note_into_sections(note)
    assert "cough" in sections["S"]
    assert "99" in sections["O"]
    assert "viral" in sections["A"]
    assert "fluids" in sections["P"]


def test_jaccard():
    assert jaccard(frozenset("ab"), frozenset("ab")) == 1.0
    assert jaccard(frozenset("ab"), frozenset("cd")) == 0.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_assign_labels_threshold():
    note = "the patient has low back pain for eight years"
    utts = [
        Utterance("Patient", "the patient has low back pain for eight years"),
        Utterance("Doctor", "completely unrelated greeting today"),
    ]
    assign_utterance_labels(utts, "S", note, threshold=0.5)
    assert utts[0].label == "S"
    assert utts[1].label == "none"
