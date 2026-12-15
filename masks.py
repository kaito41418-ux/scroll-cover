"""Summarize binary tiled mask TIFFs without allocating the full raster."""

from pathlib import Path

import numpy as np
import tifffile

CELL = 32


def cells(mask, ink=None, exclude=None):
    """Count supervised pixels per cell. Optionally audit positive pixels."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        paths = [mask] + ([ink] if ink else []) + ([exclude] if exclude else [])
        pages = [stack.enter_context(tifffile.TiffFile(p)).pages[0] for p in paths]
        first = pages[0]
        h, w = first.shape
        th, tw = first.tilelength, first.tilewidth
        for a in pages:
            if (
                not a.is_tiled
                or a.shape != (h, w)
                or a.tilelength != th
                or a.tilewidth != tw
                or a.samplesperpixel != 1
                or th % CELL
                or tw % CELL
                or a.tags.valueof("Orientation", 1) != 1
            ):
                raise ValueError(
                    "expected aligned top-left tiled grayscale TIFFs, tiles divisible by 32"
                )
        dims = ((h + CELL - 1) // CELL, (w + CELL - 1) // CELL)
        counts = np.zeros(dims, dtype=np.int32)
        positives = np.zeros_like(counts) if ink else None
        streams = [a.segments(maxworkers=1, sort=False) for a in pages]
        for tiles in zip(*streams, strict=True):
            pos = tiles[0][1]
            if not all(t[1] == pos for t in tiles):
                raise ValueError("misaligned tiles")
            y, x = pos[2:4]
            tile = tiles[0][0]
            if tile is None or not np.any(tile):
                continue
            good = tile[0, :, :, 0] > 0
            good[h - y :, :] = False
            good[:, w - x :] = False
            if exclude and tiles[-1][0] is not None:
                good &= tiles[-1][0][0, :, :, 0] == 0

            def put(a, b):
                part = a[y // CELL : (y + th) // CELL, x // CELL : (x + tw) // CELL]
                part[:] = b.reshape(th // CELL, CELL, tw // CELL, CELL).sum(
                    axis=(1, 3)
                )[: part.shape[0], : part.shape[1]]

            put(counts, good)
            if ink and tiles[1][0] is not None:
                put(positives, good & (tiles[1][0][0, :, :, 0] > 0))
        return counts, positives


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    for mask in sorted(folder.glob("*_supervision_mask.tif")):
        name = mask.name.split("_")[0]
        a, b = cells(mask, folder / (name + "_inklabels.tif"))
        np.savez_compressed(folder / (name + ".npz"), counts=a, ink=b)
        print(name, a.shape, a.sum(), b.sum(), flush=True)
