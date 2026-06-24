"""TF-IDF + logistic-regression utterance classifier.

Fast, interpretable Stage 1 variant. Produces p(y | utterance, context) over the
five labels S/O/A/P/none for beam-search routing.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

from src.config import CLASSIFIER_LABELS, CONFIG

logger = logging.getLogger(__name__)


class TfidfLRClassifier:
    """TF-IDF vectorizer feeding a multinomial logistic-regression head."""

    def __init__(self) -> None:
        self.labels: list[str] = list(CLASSIFIER_LABELS)
        self._vectorizer = None
        self._clf = None

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfLRClassifier":
        """Fit the vectorizer and classifier on context texts and SOAP labels."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self._vectorizer = TfidfVectorizer(
            max_features=CONFIG.tfidf_max_features,
            ngram_range=(1, CONFIG.tfidf_ngram_max),
            sublinear_tf=True,
        )
        x = self._vectorizer.fit_transform(texts)
        self._clf = LogisticRegression(
            C=CONFIG.lr_C,
            max_iter=CONFIG.lr_max_iter,
            class_weight="balanced",
            random_state=CONFIG.seed,
        )
        self._clf.fit(x, labels)
        # Align label ordering to the fitted classifier classes.
        self.labels = list(self._clf.classes_)
        logger.info("fit TF-IDF+LR on %d instances, classes=%s", len(texts), self.labels)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return an (n, n_labels) probability matrix aligned to self.labels."""
        if self._clf is None or self._vectorizer is None:
            raise RuntimeError("classifier is not fitted or loaded")
        x = self._vectorizer.transform(texts)
        return self._clf.predict_proba(x)

    def predict(self, texts: list[str]) -> list[str]:
        """Return the argmax label for each text."""
        proba = self.predict_proba(texts)
        return [self.labels[i] for i in proba.argmax(axis=1)]

    def save(self, path: str | Path) -> None:
        """Pickle the fitted vectorizer, classifier, and label order to path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {"vectorizer": self._vectorizer, "clf": self._clf, "labels": self.labels}, f
            )
        logger.info("saved TF-IDF+LR to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfLRClassifier":
        """Load a pickled TF-IDF+LR classifier from path."""
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        model = cls()
        model._vectorizer = state["vectorizer"]
        model._clf = state["clf"]
        model.labels = state["labels"]
        return model
