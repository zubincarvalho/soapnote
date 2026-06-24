"""FLAN-T5-base section generator and coherence scorer.

Stage 2 maps the utterances assigned to a section into section note text. The same
model provides the coherence term for beam-search routing: the average per-token
log-likelihood of a section's assembled text conditioned on its section tag.
Supports MPS, CUDA, and CPU.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import CONFIG, SECTION_NAMES, device, set_seed

logger = logging.getLogger(__name__)


def format_source(section: str, text: str) -> str:
    """Format the section-tagged generator input '[SECTION=S] <text>'."""
    return f"[SECTION={section}] {text}".strip()


class FlanT5Generator:
    """Fine-tunable FLAN-T5-base generator with a teacher-forced coherence scorer."""

    def __init__(self) -> None:
        self.device = device()
        self._tokenizer = None
        self._model = None
        self._score_cache: dict[tuple[str, str], float] = {}

    def _ensure_loaded(self, from_pretrained: str | None = None) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        name = from_pretrained or CONFIG.flan_model
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(name)
        if self._model is None:
            self._model = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device)

    def train(self, sources: list[str], targets: list[str]) -> "FlanT5Generator":
        """Fine-tune on section-tagged sources and reference section texts.

        Optimizer AdamW, learning rate 5e-5, cross-entropy loss.
        """
        import torch
        from torch.utils.data import DataLoader

        set_seed(CONFIG.seed)
        self._ensure_loaded()
        self._score_cache.clear()

        def collate(batch):
            srcs, tgts = zip(*batch)
            model_inputs = self._tokenizer(
                list(srcs),
                truncation=True,
                padding=True,
                max_length=CONFIG.flan_max_source_length,
                return_tensors="pt",
            )
            labels = self._tokenizer(
                list(tgts),
                truncation=True,
                padding=True,
                max_length=CONFIG.flan_max_target_length,
                return_tensors="pt",
            ).input_ids
            labels[labels == self._tokenizer.pad_token_id] = -100
            model_inputs["labels"] = labels
            return model_inputs

        data = list(zip(sources, targets))
        loader = DataLoader(
            data, batch_size=CONFIG.flan_batch_size, shuffle=True, collate_fn=collate
        )
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=CONFIG.flan_lr)
        self._model.train()
        for epoch in range(CONFIG.flan_epochs):
            running = 0.0
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                optimizer.zero_grad()
                out = self._model(**batch)
                out.loss.backward()
                optimizer.step()
                running += out.loss.item()
            logger.info("flan epoch %d loss %.4f", epoch + 1, running / max(1, len(loader)))
        return self

    def generate_section(
        self, section: str, text: str, max_length: int | None = None
    ) -> str:
        """Generate note text for one section from its assigned utterance text.

        max_length overrides the default target length, letting callers vary the
        note's verbosity. Falls back to CONFIG.flan_max_target_length when None.
        """
        import torch

        self._ensure_loaded()
        self._model.eval()
        target_len = max_length or CONFIG.flan_max_target_length
        enc = self._tokenizer(
            format_source(section, text),
            truncation=True,
            max_length=CONFIG.flan_max_source_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self._model.generate(
                **enc, max_length=target_len, num_beams=4
            )
        return self._tokenizer.decode(out[0], skip_special_tokens=True)

    def score_section(self, section: str, text: str) -> float:
        """Return average per-token log-likelihood of text as section output.

        Conditioned on the section tag via teacher forcing. Empty text scores 0.0.
        Results are cached by (section, text).
        """
        import torch

        if not text.strip():
            return 0.0
        key = (section, text)
        if key in self._score_cache:
            return self._score_cache[key]
        self._ensure_loaded()
        self._model.eval()
        source = format_source(section, SECTION_NAMES.get(section, section))
        enc = self._tokenizer(
            source,
            truncation=True,
            max_length=CONFIG.flan_max_source_length,
            return_tensors="pt",
        ).to(self.device)
        labels = self._tokenizer(
            text,
            truncation=True,
            max_length=CONFIG.flan_max_target_length,
            return_tensors="pt",
        ).input_ids.to(self.device)
        with torch.no_grad():
            loss = self._model(**enc, labels=labels).loss
        score = -float(loss.item())  # mean log p per token
        self._score_cache[key] = score
        return score

    def save(self, path: str | Path) -> None:
        """Save the fine-tuned generator and tokenizer to a directory at path."""
        if self._model is None:
            raise RuntimeError("nothing to save; generator is not loaded")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        logger.info("saved FLAN-T5 generator to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "FlanT5Generator":
        """Load a fine-tuned generator directory from path."""
        gen = cls()
        gen._ensure_loaded(from_pretrained=str(path))
        return gen
