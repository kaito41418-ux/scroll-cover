"""Fetch only the 10 public mask TIFFs and verify them against the study manifest."""

import hashlib
import json
import sys
from pathlib import Path

SEGMENTS = {
    "phercparis4": "w00_20231016151002",
    "0139": "w016_2025010815",
    "0500p2": "-1",
    "0009b": "auto_grown_20250919055754487_inp_hr_2um",
    "841": "auto_grown_20260220144552896",
}


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = json.loads(Path(__file__).with_name("sha256.json").read_text())
    batch = []
    for name, segment in SEGMENTS.items():
        for kind in ["supervision_mask", "inklabels"]:
            local = folder / f"{name}_{kind}.tif"
            remote = f"ink/{name}/{segment}/{segment}_{kind}.tif"
            if not local.exists():
                batch.append((remote, local))
    if batch:
        from huggingface_hub import HfApi

        HfApi(token=False).download_bucket_files(
            "scrollprize/datasets", batch, raise_on_missing_files=True
        )
    for name, expected in manifest.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"{name} differs from the study snapshot. Check the download and dataset version."
            )
    print("Verified", len(manifest), "TIFFs")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
