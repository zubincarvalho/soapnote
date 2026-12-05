"""Structured routing: prior correction, speaker-conditioned transitions, coverage.

Assigns each span s_i, spoken by r_i, to a section a_i in {S, O, A, P} by maximizing

    score(a) = sum_i [ log p~(a_i | s_i) + log T(a_i | a_{i-1}, r_i) ] + mu * |C(a)|

where p~(k | s) is proportional to p(k | s) / pi_k^alpha and C(a) is the set of O, A
and P sections used at least once. Decoding is exact Viterbi over the 32 augmented
states (section, covered subset of {O, A, P}).
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import SOAP_SECTIONS
from src.data.loader import ProcessedExample

logger = logging.getLogger(__name__)

START = "START"
SPEAKERS: tuple[str, ...] = ("Doctor", "Patient")
COVERAGE_SECTIONS: frozenset[str] = frozenset({"O", "A", "P"})
_PROB_FLOOR = 1e-12
_SUM_TOL = 1e-9

# An augmented Viterbi state: the current section and the O/A/P sections used so far.
State = tuple[str, frozenset[str]]


@dataclass
class RoutingModel:
    """Section priors pi_k and transitions T[speaker][prev][cur], prev including START."""

    priors: dict[str, float]
    transitions: dict[str, dict[str, dict[str, float]]]


# --- Fitting ---------------------------------------------------------------


def _labeled_sequence(example: ProcessedExample) -> list[tuple[str, str]]:
    """Return the (speaker, label) pairs of an example's non-'none' utterances."""
    return [(u.speaker, u.label) for u in example.utterances if u.label in SOAP_SECTIONS]


def _smoothed(counts: Counter, keys: tuple[str, ...]) -> dict[str, float]:
    """Add-one smoothed distribution over keys from counts."""
    total = sum(counts[k] for k in keys) + len(keys)
    return {k: (counts[k] + 1) / total for k in keys}


def fit_routing_model(examples: list[ProcessedExample]) -> RoutingModel:
    """Estimate add-one smoothed priors and speaker-conditioned transitions from gold labels.

    Transitions count consecutive non-'none' labels within a dialogue, skipping 'none'
    utterances, keyed by the speaker of the current utterance.
    """
    label_counts: Counter = Counter()
    pair_counts: dict[str, dict[str, Counter]] = {}
    for example in examples:
        prev = START
        for speaker, label in _labeled_sequence(example):
            label_counts[label] += 1
            rows = pair_counts.setdefault(speaker, {})
            rows.setdefault(prev, Counter())[label] += 1
            prev = label

    speakers = sorted(set(SPEAKERS) | set(pair_counts))
    transitions = {
        speaker: {
            prev: _smoothed(pair_counts.get(speaker, {}).get(prev, Counter()), SOAP_SECTIONS)
            for prev in (START, *SOAP_SECTIONS)
        }
        for speaker in speakers
    }
    priors = _smoothed(label_counts, SOAP_SECTIONS)
    logger.info("fit routing model on %d examples, %d labeled utterances",
                len(examples), sum(label_counts.values()))
    return RoutingModel(priors=priors, transitions=transitions)


def check_normalized(model: RoutingModel) -> None:
    """Raise ValueError unless the priors and every transition row sum to 1."""
    if abs(sum(model.priors.values()) - 1.0) > _SUM_TOL:
        raise ValueError(f"priors sum to {sum(model.priors.values())}")
    for speaker, rows in model.transitions.items():
        for prev, row in rows.items():
            if abs(sum(row.values()) - 1.0) > _SUM_TOL:
                raise ValueError(f"T[{speaker}][{prev}] sums to {sum(row.values())}")


def save_routing_model(model: RoutingModel, path: Path) -> None:
    """Write the model as JSON to path, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(model), indent=2), encoding="utf-8")


def load_routing_model(path: Path) -> RoutingModel:
    """Read a model saved by save_routing_model."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return RoutingModel(priors=data["priors"], transitions=data["transitions"])


# --- Scoring pieces --------------------------------------------------------


def correct_priors(
    probs: list[dict[str, float]], priors: dict[str, float], alpha: float
) -> list[dict[str, float]]:
    """Return p~(k|s) proportional to p(k|s) / pi_k^alpha, renormalized over S, O, A, P."""
    corrected: list[dict[str, float]] = []
    for prob in probs:
        raw = {k: prob.get(k, 0.0) / priors[k] ** alpha for k in SOAP_SECTIONS}
        total = sum(raw.values())
        if total <= 0:
            corrected.append({k: 1.0 / len(SOAP_SECTIONS) for k in SOAP_SECTIONS})
        else:
            corrected.append({k: v / total for k, v in raw.items()})
    return corrected


def _log(p: float) -> float:
    return math.log(max(p, _PROB_FLOOR))


def transition_logprob(
    model: RoutingModel, speaker: str, prev: str, cur: str, use_transitions: bool = True
) -> float:
    """Return log T(cur | prev, speaker); 0 when transitions are off, uniform for unknown speakers."""
    if not use_transitions:
        return 0.0
    rows = model.transitions.get(speaker)
    if rows is None:
        return math.log(1.0 / len(SOAP_SECTIONS))
    return _log(rows[prev][cur])


def _covered(previous: frozenset[str], section: str) -> frozenset[str]:
    """Add section to the covered set if it is O, A or P."""
    return previous | {section} if section in COVERAGE_SECTIONS else previous


# --- Decoding --------------------------------------------------------------


def viterbi_route(
    probs: list[dict[str, float]],
    speakers: list[str],
    model: RoutingModel,
    alpha: float = 0.0,
    mu: float = 0.0,
    use_transitions: bool = True,
) -> list[str]:
    """Return the exact score-maximizing assignment via Viterbi over (section, covered) states."""
    if len(probs) != len(speakers):
        raise ValueError("probs and speakers must have the same length")
    if not probs:
        return []
    emissions = [
        {k: _log(p) for k, p in row.items()}
        for row in correct_priors(probs, model.priors, alpha)
    ]

    scores: dict[State, float] = {}
    for k in SOAP_SECTIONS:
        trans = transition_logprob(model, speakers[0], START, k, use_transitions)
        scores[(k, _covered(frozenset(), k))] = emissions[0][k] + trans
    backpointers: list[dict[State, State]] = []

    for i in range(1, len(probs)):
        new_scores: dict[State, float] = {}
        pointers: dict[State, State] = {}
        for prev_state, prev_score in scores.items():
            prev_section, prev_cov = prev_state
            for k in SOAP_SECTIONS:
                trans = transition_logprob(model, speakers[i], prev_section, k, use_transitions)
                state = (k, _covered(prev_cov, k))
                candidate = prev_score + trans + emissions[i][k]
                if state not in new_scores or candidate > new_scores[state]:
                    new_scores[state] = candidate
                    pointers[state] = prev_state
        scores = new_scores
        backpointers.append(pointers)

    best = max(scores, key=lambda s: scores[s] + mu * len(s[1]))
    return _backtrack(best, backpointers)


def _backtrack(final: State, backpointers: list[dict[State, State]]) -> list[str]:
    """Follow back-pointers from the final state to recover the section sequence."""
    states = [final]
    for pointers in reversed(backpointers):
        states.append(pointers[states[-1]])
    return [section for section, _ in reversed(states)]


def vote_route(
    probs: list[dict[str, float]], model: RoutingModel, alpha: float = 0.0
) -> list[str]:
    """Assign every span the section maximizing sum_i log p~(k | s_i)."""
    if not probs:
        return []
    corrected = correct_priors(probs, model.priors, alpha)
    totals = {k: sum(_log(row[k]) for row in corrected) for k in SOAP_SECTIONS}
    winner = max(SOAP_SECTIONS, key=lambda k: totals[k])
    return [winner] * len(probs)
