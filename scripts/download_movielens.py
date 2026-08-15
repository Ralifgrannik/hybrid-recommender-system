"""Download and safely extract MovieLens latest-small from GroupLens."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download(destination: str | Path = "data") -> Path:
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "ml-latest-small.zip"
    urllib.request.urlretrieve(DATASET_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError("dataset archive contains an unsafe path")
        bundle.extractall(destination)
    archive.unlink()
    return destination / "ml-latest-small"


def main() -> None:
    target = download()
    print(f"MovieLens extracted to {target}")


if __name__ == "__main__":
    main()
