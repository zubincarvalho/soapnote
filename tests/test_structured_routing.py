"""Tests for the structured router: fitting, prior correction, Viterbi and vote."""

import itertools
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SOAP_SECTIONS
from src.data.loader import ProcessedExample, Utterance
from src.search.beam_routing import greedy_route
from src.search.structured_routing import (
    START,
    RoutingModel,
    check_normalized,
    correct_priors,
    fit_routing_model,
    load_routing_model,
    save_routing_model,
    viterbi_route,
    vote_route,
)

SEED = 221


def random_probs(rng: random.Random, m: int) -> list[dict[str, float]]:
    """m random strictly positive distributions over S, O, A, P."""
    rows = []
    for _ in range(m):
        raw = [rng.random() + 1e-3 for _ in SOAP_SECTIONS]
        total = sum(raw)
        rows.append({k: v / total for k, v in zip(SOAP_SECTIONS, raw)})
    return rows


def random_model(rng: random.Random) -> RoutingModel:
    """A routing model with random priors and random transition rows."""
    def dist() -> dict[str, float]:
        raw = [rng.random() + 1e-3 for _ in SOAP_SECTIONS]
        return {k: v / sum(raw) for k, v in zip(SOAP_SECTIONS, raw)}

    transitions = {
        speaker: {prev: dist() for prev in (START, *SOAP_SECTIONS)}
        for speaker in ("Doctor", "Patient")
    }
    return RoutingModel(priors=dist(), transitions=transitions)


def uniform_model() -> RoutingModel:
    uniform = {k: 0.25 for k in SOAP_SECTIONS}
    transitions = {
        speaker: {prev: dict(uniform) for prev in (START, *SOAP_SECTIONS)}
        for speaker in ("Doctor", "Patient")
    }
    return RoutingModel(priors=dict(uniform), transitions=transitions)


def brute_force_score(assignment, probs, speakers, model, alpha, mu, use_transitions):
    """Score one assignment directly from the objective, independent of Viterbi."""
    total = 0.0
    prev = START
    for i, section in enumerate(assignment):
        weights = {k: probs[i][k] / model.priors[k] ** alpha for k in SOAP_SECTIONS}
        total += math.log(weights[section] / sum(weights.values()))
        if use_transitions:
            total += math.log(model.transitions[speakers[i]][prev][section])
        prev = section
    covered = {k for k in assignment if k in ("O", "A", "P")}
    return total + mu * len(covered)


def make_example(labels: list[str], speakers: list[str]) -> ProcessedExample:
    utterances = [Utterance(speaker=s, text="x", label=l) for s, l in zip(speakers, labels)]
    return ProcessedExample(
        id="0", soap_section="S", section_header="GENHX", section_text="", utterances=utterances
    )


# --- Fitting ---------------------------------------------------------------


def test_fit_counts_skip_none_and_condition_on_speaker():
    example = make_example(["S", "none", "S", "O"], ["Patient", "Doctor", "Patient", "Doctor"])
    model = fit_routing_model([example])
    check_normalized(model)
    # Priors: S=2, O=1 over 3 labels, add-one over 4 sections gives a denominator of 7.
    assert model.priors["S"] == pytest.approx(3 / 7)
    assert model.priors["O"] == pytest.approx(2 / 7)
    # Pairs: (START->S, Patient), (S->S, Patient) skipping 'none', (S->O, Doctor).
    assert model.transitions["Patient"][START]["S"] == pytest.approx(2 / 5)
    assert model.transitions["Patient"]["S"]["S"] == pytest.approx(2 / 5)
    assert model.transitions["Doctor"]["S"]["O"] == pytest.approx(2 / 5)
    assert model.transitions["Doctor"]["S"]["S"] == pytest.approx(1 / 5)
    assert model.transitions["Doctor"]["A"]["P"] == pytest.approx(1 / 4)


def test_save_and_load_round_trip(tmp_path):
    model = random_model(random.Random(SEED))
    path = tmp_path / "routing" / "model.json"
    save_routing_model(model, path)
    assert load_routing_model(path) == model


def test_correct_priors_alpha_zero_is_identity_and_alpha_one_divides_prior():
    priors = {"S": 0.7, "O": 0.1, "A": 0.1, "P": 0.1}
    probs = [{"S": 0.7, "O": 0.1, "A": 0.1, "P": 0.1}]
    assert correct_priors(probs, priors, 0.0)[0] == pytest.approx(probs[0])
    assert correct_priors(probs, priors, 1.0)[0] == pytest.approx({k: 0.25 for k in SOAP_SECTIONS})


# --- Viterbi ---------------------------------------------------------------


@pytest.mark.parametrize("m", range(1, 7))
@pytest.mark.parametrize("mu", [0.0, 1.5])
@pytest.mark.parametrize("alpha", [0.0, 0.7])
@pytest.mark.parametrize("use_transitions", [True, False])
def test_viterbi_matches_brute_force(m, mu, alpha, use_transitions):
    rng = random.Random(SEED * 100 + m)
    for _ in range(3):
        probs = random_probs(rng, m)
        speakers = [rng.choice(["Doctor", "Patient"]) for _ in range(m)]
        model = random_model(rng)
        args = (probs, speakers, model, alpha, mu, use_transitions)
        best = max(itertools.product(SOAP_SECTIONS, repeat=m),
                   key=lambda a: brute_force_score(a, *args))
        got = viterbi_route(probs, speakers, model, alpha=alpha, mu=mu,
                            use_transitions=use_transitions)
        assert brute_force_score(got, *args) == pytest.approx(brute_force_score(best, *args))
        assert got == list(best)


def test_viterbi_uniform_equals_greedy():
    rng = random.Random(SEED)
    for m in range(1, 20):
        probs = random_probs(rng, m)
        speakers = [rng.choice(["Doctor", "Patient"]) for _ in range(m)]
        got = viterbi_route(probs, speakers, uniform_model(), alpha=0.0, mu=0.0)
        assert got == greedy_route(["x"] * m, probs)


def test_viterbi_empty_dialogue():
    assert viterbi_route([], [], uniform_model(), alpha=0.5, mu=1.0) == []


# --- Vote ------------------------------------------------------------------


def test_vote_assigns_one_section_to_every_span():
    rng = random.Random(SEED)
    model = random_model(rng)
    for m in range(1, 10):
        probs = random_probs(rng, m)
        assignment = vote_route(probs, model, alpha=0.5)
        assert len(assignment) == m
        assert len(set(assignment)) == 1


def test_vote_picks_max_summed_log_prob():
    probs = [{"S": 0.4, "O": 0.5, "A": 0.05, "P": 0.05},
             {"S": 0.4, "O": 0.3, "A": 0.15, "P": 0.15}]
    # S: log .4 + log .4 = -1.83 beats O: log .5 + log .3 = -1.90.
    assert vote_route(probs, uniform_model()) == ["S", "S"]


def test_vote_empty_dialogue():
    assert vote_route([], uniform_model(), alpha=0.5) == []
