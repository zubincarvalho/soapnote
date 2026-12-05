"""Fit the structured router's priors and transitions on train gold labels.

Checks that priors and every transition row sum to 1, logs the priors and
self-transition probabilities, and writes results/routing/routing_model.json.

Usage: python scripts/fit_routing_model.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, SOAP_SECTIONS
from src.data.preprocessing import load_cached
from src.search.structured_routing import (
    check_normalized,
    fit_routing_model,
    save_routing_model,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("fit_routing_model")

DEFAULT_OUT = RESULTS_DIR / "routing" / "routing_model.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    examples = load_cached("train")
    model = fit_routing_model(examples)
    check_normalized(model)
    logger.info("priors and all transition rows sum to 1")

    for k in SOAP_SECTIONS:
        logger.info("prior pi_%s = %.4f", k, model.priors[k])
    for speaker, rows in model.transitions.items():
        for k in SOAP_SECTIONS:
            logger.info("T(%s | %s, %s) = %.4f", k, k, speaker, rows[k][k])

    save_routing_model(model, args.out)
    logger.info("saved routing model to %s", args.out)


if __name__ == "__main__":
    main()
