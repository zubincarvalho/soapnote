"""Zero-shot GPT-4o-mini SOAP-note baseline.

One prompt per dialogue, no in-context examples, no fine-tuning. Output is parsed
into S/O/A/P sections by header. Requires the OPENAI_API_KEY environment variable.
"""

from __future__ import annotations

import logging
import re

from src.config import CONFIG
from src.data.preprocessing import split_note_into_sections

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = (
    "Given the following doctor-patient conversation, produce a SOAP note with "
    "four sections labeled S, O, A, P. Do not invent clinical content not present "
    "in the dialogue. Conversation: {dialogue}"
)


SECTION_WORDS = {"subjective": "S", "objective": "O", "assessment": "A", "plan": "P"}
_MARKDOWN_RE = re.compile(r"[*#]+")
# A header-only line such as "S: Subjective", "S (Subjective)", "Subjective:" or "S:".
_HEADER_RE = re.compile(
    r"^(?:([SOAP])\s*(?:[:\-]|\()?\s*)?(subjective|objective|assessment|plan)?\)?\s*:?$",
    re.IGNORECASE,
)


def normalize_note(note: str) -> str:
    """Strip markdown and rewrite header-only lines as "S:", "O:", "A:" or "P:".

    GPT writes headers like "**S: Subjective**", which split_note_into_sections
    does not match. Body lines keep their text with markdown emphasis removed.
    """
    out: list[str] = []
    for line in note.splitlines():
        text = _MARKDOWN_RE.sub("", line).strip()
        match = _HEADER_RE.match(text) if text else None
        if match and (match.group(1) or match.group(2)):
            letter = match.group(1) or SECTION_WORDS[match.group(2).lower()]
            word = match.group(2)
            if not match.group(1) or not word or SECTION_WORDS[word.lower()] == letter.upper():
                out.append(f"{letter.upper()}:")
                continue
        out.append(text)
    return "\n".join(out)


def _client():
    from openai import OpenAI

    return OpenAI()


def generate_note(dialogue: str, client=None) -> str:
    """Return the raw SOAP note text for one dialogue from GPT-4o-mini."""
    client = client or _client()
    response = client.chat.completions.create(
        model=CONFIG.gpt_model,
        temperature=CONFIG.gpt_temperature,
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(dialogue=dialogue)}],
    )
    return response.choices[0].message.content or ""


def generate_sections(dialogue: str, client=None) -> dict[str, str]:
    """Return the parsed S/O/A/P section dict for one dialogue."""
    return split_note_into_sections(normalize_note(generate_note(dialogue, client)))


def run_baseline(dialogues: list[str]) -> list[dict[str, str]]:
    """Generate parsed SOAP sections for many dialogues. Returns per-dialogue dicts."""
    client = _client()
    results: list[dict[str, str]] = []
    for i, dialogue in enumerate(dialogues):
        results.append(generate_sections(dialogue, client))
        if (i + 1) % 25 == 0:
            logger.info("baseline generated %d/%d", i + 1, len(dialogues))
    return results
