"""End-to-end SOAP pipeline: classify utterances, route to sections, generate.

Ties Stage 1 (classifier), the search-based router, and Stage 2 (generator) into
a single pass over dialogues. Returns predicted SOAP sections and the per-utterance
section assignment used for routing accuracy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.config import CONFIG, SOAP_SECTIONS
from src.data.loader import ProcessedExample
from src.data.preprocessing import context_text
from src.search.beam_routing import (
    assemble_sections,
    beam_route,
    greedy_route,
    soap_probs,
)
from src.search.structured_routing import RoutingModel, viterbi_route, vote_route

SEARCH_MODES: tuple[str, ...] = ("greedy", "beam", "viterbi", "vote")

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Per-dialogue pipeline result: section texts and the span assignment."""

    sections: dict[str, str]
    assignment: list[str]


def _context_inputs(example: ProcessedExample, window: int) -> list[str]:
    return [context_text(example.utterances, i, window) for i in range(len(example.utterances))]


def route(
    example: ProcessedExample,
    probs: list[dict[str, float]],
    search: str,
    generator=None,
    routing_model: RoutingModel | None = None,
    alpha: float | None = None,
    mu: float | None = None,
    use_transitions: bool | None = None,
) -> list[str]:
    """Return one SOAP section per utterance using the chosen search mode.

    beam needs a generator. viterbi and vote need a routing_model. alpha, mu and
    use_transitions default to the CONFIG routing values.
    """
    utterance_texts = [u.text for u in example.utterances]
    if search == "greedy":
        return greedy_route(utterance_texts, probs)
    if search == "beam":
        if generator is None:
            raise ValueError("beam search needs a generator for coherence scoring")
        return beam_route(utterance_texts, probs, generator)
    a = CONFIG.routing_alpha if alpha is None else alpha
    if search in ("viterbi", "vote") and routing_model is None:
        raise ValueError(f"search '{search}' needs a routing_model")
    if search == "viterbi":
        speakers = [u.speaker for u in example.utterances]
        return viterbi_route(
            probs,
            speakers,
            routing_model,
            alpha=a,
            mu=CONFIG.routing_mu if mu is None else mu,
            use_transitions=(
                CONFIG.routing_use_transitions if use_transitions is None else use_transitions
            ),
        )
    if search == "vote":
        return vote_route(probs, routing_model, alpha=a)
    raise ValueError(f"unknown search mode '{search}'; choices: {SEARCH_MODES}")


def example_probs(
    example: ProcessedExample, classifier, window: int | None = None
) -> list[dict[str, float]]:
    """Return the classifier's S, O, A, P distribution for each utterance."""
    win = CONFIG.context_window if window is None else window
    if not example.utterances:
        return []
    return soap_probs(classifier, _context_inputs(example, win))


def run_example(
    example: ProcessedExample,
    classifier,
    generator,
    search: str = "beam",
    window: int | None = None,
    routing_model: RoutingModel | None = None,
    routing_overrides: dict | None = None,
) -> PipelineOutput:
    """Run the full pipeline on one dialogue and return its SOAP sections.

    With generator=None, routing still runs and every section is left empty.
    routing_overrides may set alpha, mu and use_transitions for viterbi and vote.
    """
    utterance_texts = [u.text for u in example.utterances]
    if not utterance_texts:
        return PipelineOutput(sections={s: "" for s in SOAP_SECTIONS}, assignment=[])

    probs = example_probs(example, classifier, window)
    assignment = route(
        example, probs, search, generator, routing_model, **(routing_overrides or {})
    )
    if generator is None:
        return PipelineOutput(sections={s: "" for s in SOAP_SECTIONS}, assignment=assignment)

    grouped = assemble_sections(utterance_texts, assignment)
    sections = {
        s: generator.generate_section(s, " ".join(grouped[s]).strip()) if grouped[s] else ""
        for s in SOAP_SECTIONS
    }
    return PipelineOutput(sections=sections, assignment=assignment)


def run_pipeline(
    examples: list[ProcessedExample],
    classifier,
    generator,
    search: str = "beam",
    routing_model: RoutingModel | None = None,
    routing_overrides: dict | None = None,
) -> list[PipelineOutput]:
    """Run the pipeline over many dialogues. Returns a PipelineOutput per example."""
    outputs: list[PipelineOutput] = []
    for i, example in enumerate(examples):
        outputs.append(
            run_example(
                example,
                classifier,
                generator,
                search,
                routing_model=routing_model,
                routing_overrides=routing_overrides,
            )
        )
        if (i + 1) % 25 == 0:
            logger.info("pipeline processed %d/%d", i + 1, len(examples))
    return outputs
