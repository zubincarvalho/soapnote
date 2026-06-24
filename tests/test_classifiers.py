"""Tests for the TF-IDF + logistic-regression classifier interface.

BioBERT is not exercised here because it requires a model download; its interface
mirrors TfidfLRClassifier (labels, predict_proba, predict, save, load).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classifiers.tfidf_lr import TfidfLRClassifier


def _toy_data():
    texts = [
        "patient reports headache and nausea",
        "patient has chest pain for two days",
        "blood pressure 120 over 80 temperature normal",
        "physical exam shows clear lungs",
        "diagnosis is viral infection",
        "impression acute bronchitis",
        "plan prescribe rest and fluids follow up",
        "we will schedule a follow up next week",
    ]
    labels = ["S", "S", "O", "O", "A", "A", "P", "P"]
    return texts, labels


def test_fit_predict_shapes():
    texts, labels = _toy_data()
    clf = TfidfLRClassifier().fit(texts, labels)
    proba = clf.predict_proba(texts)
    assert proba.shape == (len(texts), len(clf.labels))
    preds = clf.predict(texts)
    assert len(preds) == len(texts)
    assert all(p in clf.labels for p in preds)


def test_save_load_roundtrip(tmp_path):
    texts, labels = _toy_data()
    clf = TfidfLRClassifier().fit(texts, labels)
    path = tmp_path / "clf.pkl"
    clf.save(path)
    loaded = TfidfLRClassifier.load(path)
    assert loaded.labels == clf.labels
    assert loaded.predict(["plan prescribe rest"]) == clf.predict(["plan prescribe rest"])
