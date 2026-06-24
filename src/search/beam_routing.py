"""Beam-search routing with coherence scoring.

Assigns each dialogue span (one utterance) to a SOAP section to maximize

    score(a) = sum_i log p(a_i | s_i) + lambda * coh(a)

where coh(a) is the mean over sections of the average per-token log-likelihood of
each section's assembled text under fine-tuned FLAN-T5. Beam search runs left to
right over spans with width K. A greedy flag disables search for ablation.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from src.config import CONFIG, SOAP_SECTIONS

logger = logging.getLogger(__name__)

_EPS = 1e-9


def soap_probs(classifier, texts: list[str]) -> list[dict[str, float]]:
    """Map a classifier's probabilities onto the four SOAP sections per text.

    The 'none' label is dropped and remaining mass is renormalized over S/O/A/P.
    """
    proba = classifier.predict_proba(texts)
    labels = classifier.labels
    out: list[dict[str, float]] = []
    for row in proba:
        raw = {labels[i]: float(row[i]) for i in range(len(labels))}
        soap = {s: raw.get(s, 0.0) for s in SOAP_SECTIONS}
        total = sum(soap.values())
        if total <= 0:
            soap = {s: 1.0 / len(SOAP_SECTIONS) for s in SOAP_SECTIONS}
        else:
            soap = {s: v / total for s, v in soap.items()}
        out.append(soap)
    return out


@dataclass
class _Beam:
    assignment: list[str] = field(default_factory=list)
    clf_logprob: float = 0.0
    sections: dict[str, list[str]] = field(
        default_factory=lambda: {s: [] for s in SOAP_SECTIONS}
    )

    def extended(self, section: str, utterance_text: str, logp: float) -> "_Beam":
        new_sections = {k: list(v) for k, v in self.sections.items()}
        new_sections[section].append(utterance_text)
        return _Beam(
            assignment=self.assignment + [section],
            clf_logprob=self.clf_logprob + logp,
            sections=new_sections,
        )


def coherence(sections: dict[str, list[str]], generator) -> float:
    """Return coh(a): mean over SOAP sections of average per-token log-likelihood."""
    total = 0.0
    for section in SOAP_SECTIONS:
        text = " ".join(sections[section]).strip()
        total += generator.score_section(section, text)
    return total / len(SOAP_SECTIONS)


def beam_route(
    utterance_texts: list[str],
    probs: list[dict[str, float]],
    generator,
    beam_width: int | None = None,
    lam: float | None = None,
) -> list[str]:
    """Return the best SOAP-section assignment via beam search over spans."""
    k = CONFIG.beam_width if beam_width is None else beam_width
    lam = CONFIG.coherence_lambda if lam is None else lam
    beams: list[_Beam] = [_Beam()]
    for text, prob in zip(utterance_texts, probs):
        candidates: list[tuple[float, _Beam]] = []
        for beam in beams:
            for section in SOAP_SECTIONS:
                logp = math.log(prob.get(section, 0.0) + _EPS)
                child = beam.extended(section, text, logp)
                score = child.clf_logprob + lam * coherence(child.sections, generator)
                candidates.append((score, child))
        candidates.sort(key=lambda c: c[0], reverse=True)
        beams = [c[1] for c in candidates[:k]]
    best = max(
        beams,
        key=lambda b: b.clf_logprob + lam * coherence(b.sections, generator),
    )
    return best.assignment


def greedy_route(
    utterance_texts: list[str], probs: list[dict[str, float]]
) -> list[str]:
    """Assign each span to its argmax classifier section. Ablation baseline."""
    return [max(prob, key=prob.get) for prob in probs]


def assemble_sections(
    utterance_texts: list[str], assignment: list[str]
) -> dict[str, list[str]]:
    """Group utterance texts into SOAP sections by their assigned labels."""
    sections: dict[str, list[str]] = {s: [] for s in SOAP_SECTIONS}
    for text, section in zip(utterance_texts, assignment):
        if section in sections:
            sections[section].append(text)
    return sections
