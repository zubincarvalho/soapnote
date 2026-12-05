"""Tests for the web demo's router choice, with stub models and no server."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))

import app as web_app  # noqa: E402
from src.config import SOAP_SECTIONS  # noqa: E402
from tests.test_pipeline_routing import StubClassifier, sticky_model  # noqa: E402


class StubGenerator:
    """Echoes the section name and the length of its input."""

    def generate_section(self, section: str, text: str, max_length: int = 160) -> str:
        return f"{section}:{len(text)}"


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setitem(web_app._MODELS, "classifier", StubClassifier([0.5, 0.2, 0.1, 0.1, 0.1]))
    monkeypatch.setitem(web_app._MODELS, "generator", StubGenerator())
    monkeypatch.setitem(web_app._MODELS, "routing_model", sticky_model())


PAYLOAD = {
    "chief_complaint": "cough",
    "notes": "Doctor: How are you?\nPatient: I have a cough.\nDoctor: Lungs are clear.",
    "vitals": "T 98.6F",
}


@pytest.mark.parametrize("router", web_app.ROUTERS)
def test_generate_returns_one_routed_entry_per_utterance(models, router):
    out = web_app._generate({**PAYLOAD, "router": router})
    assert out["router"] == router
    assert set(out["sections"]) == set(SOAP_SECTIONS)
    assert len(out["routed"]) == 5  # header line, three dialogue turns, vitals line
    assert all(r["section"] in SOAP_SECTIONS for r in out["routed"])
    assert {"speaker", "text", "section"} <= set(out["routed"][0])


def test_default_router_is_viterbi(models):
    assert web_app._generate(PAYLOAD)["router"] == "viterbi"


def test_vote_gives_one_section_to_every_utterance(models):
    out = web_app._generate({**PAYLOAD, "router": "vote"})
    assert len({r["section"] for r in out["routed"]}) == 1


def test_unknown_router_is_rejected(models):
    with pytest.raises(ValueError, match="unknown router"):
        web_app._generate({**PAYLOAD, "router": "beam"})
