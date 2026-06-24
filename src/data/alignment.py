"""Per-utterance SOAP labels via entity-to-span token overlap (Jaccard).

Each MTS-Dialog example carries one gold SOAP section. Following the report, note
entity mentions are aligned back to dialogue spans by token overlap: an utterance
is labeled with the example's section when one of its content-token spans overlaps
a note entity span at or above the Jaccard threshold. Filler turns that share no
clinical content with the note are labeled 'none'.
"""

from __future__ import annotations

import re

from src.config import CONFIG
from src.data.loader import Utterance

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_SPLIT_RE = re.compile(r"[.?!]\s+")

# Generic and conversational words carry no clinical content for alignment.
_STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if of to in on at for with without from by as is are was were
    be been being do does did have has had will would can could should may might must
    i you he she it we they me him her us them my your his its our their this that these
    those there here what which who whom when where why how not no yes so then than too
    very just only also about into over under again more most some any all each other
    patient doctor dr okay ok yeah yep yes well know think going get got like right sure
    good fine hello hi thanks thank today now time feel feeling tell told say said see
    going gonna let lets um uh hmm mhm mm oh out up down off
    """.split()
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Return the Jaccard index of two token sets; 0.0 if both are empty."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def entity_span_overlap(utterance_text: str, section_text: str) -> float:
    """Return the best entity-to-span Jaccard between an utterance and the note.

    Entities and dialogue spans are content-token n-grams. A shared content token
    yields a unigram-to-unigram Jaccard of 1.0, so any shared clinical token meets
    the 0.5 threshold while pure filler does not.
    """
    utok = _content_tokens(utterance_text)
    ntok = _content_tokens(section_text)
    if not utok or not ntok:
        return 0.0
    return 1.0 if utok & ntok else 0.0


def best_overlap(utterance_text: str, section_text: str) -> float:
    """Return the maximum raw-token Jaccard between an utterance and a note sentence.

    Used to rank an utterance against several candidate section texts, for example
    when deriving a routing from the baseline's generated sections.
    """
    utok = _tokens(utterance_text)
    if not utok or not section_text.strip():
        return 0.0
    best = 0.0
    for sentence in _SENT_SPLIT_RE.split(section_text.strip()):
        stok = _tokens(sentence)
        if stok:
            best = max(best, jaccard(utok, stok))
    return best


def assign_utterance_labels(
    utterances: list[Utterance],
    soap_section: str,
    section_text: str,
    threshold: float | None = None,
) -> None:
    """Set each utterance's label in place to soap_section or 'none'.

    An utterance is labeled soap_section when its best entity-span overlap meets
    the threshold and soap_section is a real SOAP bucket; otherwise 'none'.
    """
    thr = CONFIG.jaccard_threshold if threshold is None else threshold
    for u in utterances:
        if soap_section in ("S", "O", "A", "P") and entity_span_overlap(u.text, section_text) >= thr:
            u.label = soap_section
        else:
            u.label = "none"
