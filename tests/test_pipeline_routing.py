"""Tests for search-mode dispatch in src.pipeline, with a stub classifier."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SOAP_SECTIONS
from src.data.loader import ProcessedExample, Utterance
from src.pipeline import SEARCH_MODES, route, run_example
from src.search.structured_routing import START, RoutingModel


class StubClassifier:
    """Gives every text the same fixed distribution over the five labels."""

    labels = ["S", "O", "A", "P", "none"]

    def __init__(self, row: list[float]) -> None:
        self.row = row

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        return [list(self.row) for _ in texts]


def sticky_model() -> RoutingModel:
    stay = {k: {j: (0.97 if j == k else 0.01) for j in SOAP_SECTIONS} for k in SOAP_SECTIONS}
    rows = {START: {k: 0.25 for k in SOAP_SECTIONS}, **stay}
    return RoutingModel(
        priors={"S": 0.9, "O": 0.03, "A": 0.04, "P": 0.03},
        transitions={"Doctor": rows, "Patient": rows},
    )


def example(n: int) -> ProcessedExample:
    utts = [Utterance(speaker=("Doctor" if i % 2 == 0 else "Patient"), text=f"u{i}") for i in range(n)]
    return ProcessedExample(id="x", soap_section="S", section_header="GENHX", section_text="", utterances=utts)


def test_search_modes_listed():
    assert set(SEARCH_MODES) == {"greedy", "beam", "viterbi", "vote"}


@pytest.mark.parametrize("search", ["greedy", "viterbi", "vote"])
def test_routing_only_returns_assignment_and_empty_sections(search):
    clf = StubClassifier([0.5, 0.2, 0.1, 0.1, 0.1])
    out = run_example(example(4), clf, None, search=search, routing_model=sticky_model())
    assert len(out.assignment) == 4
    assert all(a in SOAP_SECTIONS for a in out.assignment)
    assert out.sections == {s: "" for s in SOAP_SECTIONS}


def test_full_prior_correction_flips_to_minority_section():
    # Raw argmax is S; dividing out pi_S = 0.9 at alpha = 1 makes O win.
    probs = [{"S": 0.6, "O": 0.3, "A": 0.05, "P": 0.05}] * 3
    ex = example(3)
    assert route(ex, probs, "greedy") == ["S"] * 3
    assert route(ex, probs, "vote", routing_model=sticky_model(), alpha=1.0) == ["O"] * 3
    assert route(ex, probs, "viterbi", routing_model=sticky_model(), alpha=1.0, mu=0.0) == ["O"] * 3


def test_structured_modes_need_routing_model():
    with pytest.raises(ValueError):
        route(example(2), [{"S": 1.0, "O": 0, "A": 0, "P": 0}] * 2, "viterbi")


def test_beam_needs_generator():
    with pytest.raises(ValueError):
        route(example(2), [{"S": 1.0, "O": 0, "A": 0, "P": 0}] * 2, "beam")


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        route(example(1), [{"S": 1.0, "O": 0, "A": 0, "P": 0}], "nope")


def test_empty_dialogue():
    out = run_example(example(0), StubClassifier([1, 0, 0, 0, 0]), None, search="viterbi", routing_model=sticky_model())
    assert out.assignment == []
