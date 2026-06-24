"""BioBERT encoder + linear classification head, fine-tuned end-to-end.

Stage 1 variant favoring accuracy over speed. Produces p(y | utterance, context)
over S/O/A/P/none for beam-search routing. Supports MPS, CUDA, and CPU.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.config import CLASSIFIER_LABELS, CONFIG, device, set_seed

logger = logging.getLogger(__name__)


class BioBERTClassifier:
    """Fine-tuned BioBERT sequence classifier over the five SOAP labels."""

    def __init__(self) -> None:
        self.labels: list[str] = list(CLASSIFIER_LABELS)
        self.label_to_id = {lab: i for i, lab in enumerate(self.labels)}
        self.device = device()
        self._tokenizer = None
        self._model = None

    def _ensure_tokenizer(self) -> None:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(CONFIG.biobert_model)

    def _encode(self, texts: list[str]):
        self._ensure_tokenizer()
        return self._tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=CONFIG.biobert_max_length,
            return_tensors="pt",
        )

    def fit(self, texts: list[str], labels: list[str]) -> "BioBERTClassifier":
        """Fine-tune BioBERT on context texts and SOAP labels."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification

        set_seed(CONFIG.seed)
        self._ensure_tokenizer()
        self._model = AutoModelForSequenceClassification.from_pretrained(
            CONFIG.biobert_model, num_labels=len(self.labels)
        ).to(self.device)

        enc = self._encode(texts)
        y = torch.tensor([self.label_to_id[lab] for lab in labels], dtype=torch.long)
        dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], y)
        loader = DataLoader(dataset, batch_size=CONFIG.biobert_batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=CONFIG.biobert_lr)
        self._model.train()
        for epoch in range(CONFIG.biobert_epochs):
            running = 0.0
            for input_ids, attn, target in loader:
                optimizer.zero_grad()
                out = self._model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attn.to(self.device),
                    labels=target.to(self.device),
                )
                out.loss.backward()
                optimizer.step()
                running += out.loss.item()
            logger.info("biobert epoch %d loss %.4f", epoch + 1, running / max(1, len(loader)))
        return self

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return an (n, n_labels) softmax probability matrix aligned to self.labels."""
        import torch

        if self._model is None:
            raise RuntimeError("classifier is not fitted or loaded")
        self._model.eval()
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = self._encode(chunk)
                logits = self._model(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                ).logits
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(probs, axis=0) if probs else np.empty((0, len(self.labels)))

    def predict(self, texts: list[str]) -> list[str]:
        """Return the argmax label for each text."""
        proba = self.predict_proba(texts)
        return [self.labels[i] for i in proba.argmax(axis=1)]

    def save(self, path: str | Path) -> None:
        """Save the fine-tuned model and tokenizer to a directory at path."""
        if self._model is None:
            raise RuntimeError("nothing to save; classifier is not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        logger.info("saved BioBERT classifier to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "BioBERTClassifier":
        """Load a fine-tuned BioBERT classifier directory from path."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = cls()
        model._tokenizer = AutoTokenizer.from_pretrained(str(path))
        model._model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(
            model.device
        )
        return model
