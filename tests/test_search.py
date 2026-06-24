"""Tests for beam-search routing, greedy routing, and probability mapping.

Uses lightweight stubs for the classifier and generator so no models are loaded.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SOAP_SECTIONS
from src.search.beam_routing import (
    assemble_sections,
    beam_route,
    coherence,
    greedy_route,
    soap_probs,
)


class StubClassifier:
    """Returns fixed probabilities; labels include 'none' to test renormalization."""

    labels = ["S", "O", "A", "P", "none"]

    def __init__(self, rows):
        self._rows = rows

    def predict_proba(self, texts):
        import numpy as np

        return np.array(self._rows[: len(texts)])


class StubGenerator:
    """Coherence prefers non-empty sections; longer assembled text scores higher."""

    def score_section(self, section, text):
        return -1.0 / (len(text.split()) + 1)


def test_soap_probs_renormalizes_dropping_none():
    clf = StubClassifier([[0.4, 0.1, 0.1, 0.2, 0.2]])
    probs = soap_probs(clf, ["x"])
    assert abs(sum(probs[0].values()) - 1.0) < 1e-6
    assert "none" not in probs[0]
    # S had the most non-none mass.
    assert max(probs[0], key=probs[0].get) == "S"


def test_greedy_route_picks_argmax():
    probs = [{"S": 0.7, "O": 0.1, "A": 0.1, "P": 0.1}, {"S": 0.1, "O": 0.1, "A": 0.1, "P": 0.7}]
    assert greedy_route(["a", "b"], probs) == ["S", "P"]


def test_beam_route_returns_valid_assignment():
    texts = ["a", "b", "c"]
    probs = [
        {"S": 0.6, "O": 0.2, "A": 0.1, "P": 0.1},
        {"S": 0.1, "O": 0.6, "A": 0.2, "P": 0.1},
        {"S": 0.1, "O": 0.1, "A": 0.2, "P": 0.6},
    ]
    assignment = beam_route(texts, probs, StubGenerator(), beam_width=4, lam=0.5)
    assert len(assignment) == 3
    assert all(a in SOAP_SECTIONS for a in assignment)


def test_assemble_and_coherence():
    sections = assemble_sections(["a", "b"], ["S", "S"])
    assert sections["S"] == ["a", "b"]
    assert sections["O"] == []
    value = coherence(sections, StubGenerator())
    assert value <= 0.0
