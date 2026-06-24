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

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Per-dialogue pipeline result: section texts and the span assignment."""

    sections: dict[str, str]
    assignment: list[str]


def _context_inputs(example: ProcessedExample, window: int) -> list[str]:
    return [context_text(example.utterances, i, window) for i in range(len(example.utterances))]


def run_example(
    example: ProcessedExample,
    classifier,
    generator,
    search: str = "beam",
    window: int | None = None,
) -> PipelineOutput:
    """Run the full pipeline on one dialogue and return its SOAP sections."""
    win = CONFIG.context_window if window is None else window
    texts = _context_inputs(example, win)
    utterance_texts = [u.text for u in example.utterances]
    if not utterance_texts:
        return PipelineOutput(sections={s: "" for s in SOAP_SECTIONS}, assignment=[])

    probs = soap_probs(classifier, texts)
    if search == "greedy":
        assignment = greedy_route(utterance_texts, probs)
    elif search == "beam":
        assignment = beam_route(utterance_texts, probs, generator)
    else:
        raise ValueError(f"unknown search mode '{search}'; use 'beam' or 'greedy'")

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
) -> list[PipelineOutput]:
    """Run the pipeline over many dialogues. Returns a PipelineOutput per example."""
    outputs: list[PipelineOutput] = []
    for i, example in enumerate(examples):
        outputs.append(run_example(example, classifier, generator, search))
        if (i + 1) % 25 == 0:
            logger.info("pipeline processed %d/%d", i + 1, len(examples))
    return outputs
