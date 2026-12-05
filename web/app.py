"""Local demo server for the SOAP note generator.

Serves the static frontend in web/static and exposes a small JSON API that runs the
real two-stage pipeline (TF-IDF classifier, structured router, fine-tuned FLAN-T5).
Stdlib only, no extra dependencies. Run: python web/app.py [--port 8000] [--router viterbi].

Endpoints:
  GET  /                 -> index.html
  GET  /static/<file>    -> static asset
  GET  /api/status       -> {"state": "loading|ready|error", "device": "...", ...}
  POST /api/generate     -> {"sections": {...}, "routed": [{"speaker", "text", "section"}], "router": ...}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG, RESULTS_DIR, ROUTING_MODEL_PATH, SOAP_SECTIONS, device, set_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("web")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Tone selector maps to generation target length.
TONE_MAX_LENGTH: dict[str, int] = {"concise": 96, "standard": 160, "detailed": 256}

# Routers the UI can pick. viterbi and vote use the CONFIG alpha and mu.
ROUTERS: tuple[str, ...] = ("greedy", "viterbi", "vote")
DEFAULT_ROUTER = "viterbi"

# Lazy-loaded pipeline state, guarded for the threading server.
_LOCK = threading.Lock()
_STATE = {
    "state": "loading",
    "device": device(),
    "detail": "",
    "routers": list(ROUTERS),
    "default_router": DEFAULT_ROUTER,
}
_MODELS: dict[str, object] = {}


def _load_models() -> None:
    """Load the classifier and generator once; record readiness in _STATE."""
    try:
        set_seed()
        from src.classifiers.tfidf_lr import TfidfLRClassifier
        from src.generation.flan_t5 import FlanT5Generator
        from src.search.structured_routing import load_routing_model

        clf_path = RESULTS_DIR / "classifiers" / "tfidf_lr.pkl"
        gen_path = RESULTS_DIR / "generation" / "flan_t5"
        if not clf_path.exists() or not gen_path.exists():
            raise FileNotFoundError(
                "trained models not found; run train_classifier.py and train_generator.py first"
            )
        logger.info("loading classifier and generator (device=%s)", _STATE["device"])
        _MODELS["classifier"] = TfidfLRClassifier.load(clf_path)
        _MODELS["generator"] = FlanT5Generator.load(gen_path)
        _MODELS["routing_model"] = load_routing_model(ROUTING_MODEL_PATH)
        _STATE["state"] = "ready"
        logger.info("models ready")
    except Exception as exc:  # noqa: BLE001 - surface any load failure to the UI
        _STATE["state"] = "error"
        _STATE["detail"] = str(exc)
        logger.error("model load failed: %s", exc)


def _build_utterances(payload: dict):
    """Turn the intake form into dialogue utterances for the pipeline."""
    from src.data.loader import Utterance
    from src.data.preprocessing import parse_dialogue

    utterances: list[Utterance] = []
    age = str(payload.get("age", "")).strip()
    sex = str(payload.get("sex", "")).strip()
    cc = str(payload.get("chief_complaint", "")).strip()
    visit = str(payload.get("visit_type", "")).strip()

    header_bits = []
    if age or sex:
        header_bits.append(f"{age}-year-old {sex}".strip())
    if cc:
        header_bits.append(f"presents with {cc}")
    if visit:
        header_bits.append(f"Visit type: {visit}")
    if header_bits:
        utterances.append(Utterance(speaker="Doctor", text=". ".join(header_bits) + "."))

    notes = str(payload.get("notes", "")).strip()
    if notes:
        utterances.extend(parse_dialogue(notes))

    vitals = str(payload.get("vitals", "")).strip()
    if vitals:
        utterances.append(Utterance(speaker="Doctor", text=f"Vitals and labs: {vitals}"))

    return utterances


def _section_inputs(payload: dict, utterances) -> dict[str, str]:
    """Ground each SOAP section in the form fields it draws from.

    The intake form already separates patient-reported history from measured
    vitals, so Subjective is grounded in the encounter notes and Objective in the
    vitals/labs field. Assessment and Plan reason over the full encounter. Sections
    with no grounding input stay empty rather than echoing another section.
    """
    cc = str(payload.get("chief_complaint", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    vitals = str(payload.get("vitals", "")).strip()
    full = " ".join(u.text for u in utterances).strip()

    history = ". ".join(part for part in (cc, notes) if part).strip()
    return {
        "S": history,
        "O": vitals,
        "A": history,
        "P": full,
    }


def _route(router: str, utterances, probs: list[dict[str, float]]) -> list[str]:
    """Assign each utterance a SOAP section with the chosen router."""
    from src.search.beam_routing import greedy_route
    from src.search.structured_routing import viterbi_route, vote_route

    if router == "greedy":
        return greedy_route([u.text for u in utterances], probs)
    model = _MODELS["routing_model"]
    if router == "vote":
        return vote_route(probs, model, alpha=CONFIG.routing_alpha)
    return viterbi_route(
        probs,
        [u.speaker for u in utterances],
        model,
        alpha=CONFIG.routing_alpha,
        mu=CONFIG.routing_mu,
        use_transitions=CONFIG.routing_use_transitions,
    )


def _generate(payload: dict) -> dict:
    """Run the pipeline on the intake form and return the four SOAP sections.

    Stage 1 (classifier) and the chosen router run for transparency and are returned
    as 'routed', one entry per utterance. Section text comes from the fine-tuned
    FLAN-T5 generator, grounded per section in the relevant intake fields.
    """
    from src.data.preprocessing import context_text
    from src.search.beam_routing import soap_probs

    router = str(payload.get("router") or _STATE["default_router"]).lower()
    if router not in ROUTERS:
        raise ValueError(f"unknown router '{router}'; choices: {', '.join(ROUTERS)}")
    utterances = _build_utterances(payload)
    if not utterances:
        raise ValueError("no encounter content provided")

    tone = str(payload.get("tone", "standard")).lower()
    max_len = TONE_MAX_LENGTH.get(tone, TONE_MAX_LENGTH["standard"])
    inputs = _section_inputs(payload, utterances)

    with _LOCK:
        classifier = _MODELS["classifier"]
        generator = _MODELS["generator"]

        texts = [
            context_text(utterances, i, CONFIG.context_window)
            for i in range(len(utterances))
        ]
        assignment = _route(router, utterances, soap_probs(classifier, texts))

        sections: dict[str, str] = {}
        for s in SOAP_SECTIONS:
            source = inputs.get(s, "").strip()
            sections[s] = (
                generator.generate_section(s, source, max_length=max_len).strip()
                if source
                else ""
            )

    routed = [
        {"speaker": u.speaker, "text": u.text, "section": a}
        for u, a in zip(utterances, assignment)
    ]
    return {"sections": sections, "routed": routed, "router": router}


class Handler(BaseHTTPRequestHandler):
    server_version = "soap-demo/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter access logs
        logger.info("%s - %s", self.address_string(), fmt % args)

    def _send_json(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json(404, {"error": "not found"})
            return
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route == "/":
            self._send_file(STATIC_DIR / "index.html")
            return
        if route == "/api/status":
            self._send_json(200, dict(_STATE))
            return
        # Serve assets by relative path. Accepts both "/app.js" (Vercel-style root
        # layout) and "/static/app.js". Guards against path traversal.
        rel = route.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/") :]
        candidate = (STATIC_DIR / rel).resolve()
        if str(candidate).startswith(str(STATIC_DIR.resolve())) and candidate.is_file():
            self._send_file(candidate)
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/generate":
            self._send_json(404, {"error": "not found"})
            return
        if _STATE["state"] != "ready":
            msg = _STATE["detail"] or "the note generator is still warming up"
            self._send_json(503, {"error": msg})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid request body"})
            return
        try:
            self._send_json(200, _generate(payload))
        except ValueError as exc:
            self._send_json(422, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            logger.exception("generation failed")
            self._send_json(500, {"error": f"generation failed: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--router", choices=list(ROUTERS), default=DEFAULT_ROUTER)
    args = parser.parse_args()
    _STATE["default_router"] = args.router

    threading.Thread(target=_load_models, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"SOAP note generator demo running at {url}")
    print("Models load in the background; the status dot turns green when ready.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
