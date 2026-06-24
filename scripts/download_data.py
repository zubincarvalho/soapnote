"""Download the MTS-Dialog CSV splits into data/raw/."""

from __future__ import annotations

import logging
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MTS_BASE_URL, RAW_DIR, SPLIT_FILES

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("download_data")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, filename in SPLIT_FILES.items():
        dest = RAW_DIR / filename
        if dest.exists():
            logger.info("%s already present, skipping", filename)
            continue
        url = f"{MTS_BASE_URL}/{filename}"
        logger.info("downloading %s -> %s", url, dest)
        urllib.request.urlretrieve(url, dest)
    print(f"Data ready in {RAW_DIR}")


if __name__ == "__main__":
    main()
