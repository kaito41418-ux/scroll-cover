"""Sensitivity check: the tutorial's 5% ink bounding-box gate, scale 0."""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile as tif

from evaluate import evaluate
from schedule import origins


def discovery(ink, coords):
    # Save per-block extents in global coordinates, without materializing a label plane.
    with tif.TiffFile(ink) as f:
        page = f.pages[0]
        h, w = page.shape
        if page.tilewidth != 256 or page.tilelength != 256:
            raise ValueError("Study TIFFs require 256x256 tiles")
        bounds = {}
        for arr, pos, _ in page.segments(maxworkers=1):
            if arr is None or not np.any(arr):
                continue
            for dy in (0, 128):
                for dx in (0, 128):
                    y, x = pos[2] + dy, pos[3] + dx
                    if y >= h or x >= w:
                        continue
                    patch = arr[
                        0, dy : dy + min(h - y, 128), dx : dx + min(w - x, 128), 0
                    ]
                    yy, xx = np.nonzero(patch)
                    if yy.size:
                        bounds[(y, x)] = (
                            int(yy.min()) + y,
                            int(xx.min()) + x,
                            int(yy.max()) + y,
                            int(xx.max()) + x,
                        )
    keep = []
    for y, x in coords:
        parts = [
            bounds[key]
            for key in ((y, x), (y + 128, x), (y, x + 128), (y + 128, x + 128))
            if key in bounds
        ]
        if parts:
            y0, x0, y1, x1 = zip(*parts)
            box = (max(y1) - min(y0) + 1) * (max(x1) - min(x0) + 1)
            if box / (min(256, h - y) * min(256, w - x)) >= 0.05:
                keep.append((y, x))
    return np.array(keep, dtype=int).reshape(-1, 2)


if __name__ == "__main__":
    results = {}
    for path in sorted(Path(sys.argv[1]).glob("*.npz")):
        with np.load(path) as data:
            a, b = data["counts"], data["ink"]
            c = discovery(path.with_name(path.stem + "_inklabels.tif"), origins(a))
            r = evaluate(a, b, c)
            results[path.stem] = r
            print(
                path.stem,
                r["n"],
                [r[k]["positive32"][1] for k in ("random", "dense", "phase", "cover")],
                flush=True,
            )
    Path("filtered.json").write_text(json.dumps(results, indent=2) + "\n")
