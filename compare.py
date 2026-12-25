"""Recompute the quarter and half budget study using a direct coverage grid."""
import json
import sys
from pathlib import Path

import numpy as np

from filtered import discovery
from schedule import origins, permutation, phase_first


def compare(counts, ink, coords):
    n = len(coords)
    coords = np.asarray(coords)
    if n < 4:
        raise ValueError("need at least four crops")
    # Direct slices, independent of the schedule's footprint lists.
    regions = [np.s_[y + 1:y + 7, x + 1:x + 7] for y, x in coords // 32]
    size = np.array([int(counts[r].sum()) for r in regions])
    dense = np.argsort(-size, kind="stable")
    phase = (coords[:, 0] // 128 % 2) * 2 + coords[:, 1] // 128 % 2
    rank = np.argsort(-np.bincount(phase, weights=size), kind="stable")
    parity = np.concatenate([dense[phase[dense] == key] for key in rank])
    rng = np.random.default_rng(42)
    orders = {
        "phase": parity,
        "greedy": permutation(counts, coords),
        "hybrid": phase_first(counts, coords),
    }
    orders.update({f"r{i}": rng.permutation(n) for i in range(32)})
    first = np.full(counts.shape, n, dtype=np.int32)
    results = {}
    for label, order in orders.items():
        np.testing.assert_array_equal(np.sort(order), np.arange(n))
        first.fill(n)
        # Walking backwards means the earliest visit wins.
        for i in range(n - 1, -1, -1):
            first[regions[order[i]]] = i
        row = []
        for grid in (counts, ink):
            # Bin n represents unreachable cells and is excluded from the denominator.
            values = np.bincount(first.ravel(), weights=grid.ravel(), minlength=n + 1)
            curve = np.cumsum(values[:-1])
            if curve[-1] <= 0:
                raise ValueError("no reachable pixels")
            row.extend([100 * curve[n // d - 1] / curve[-1] for d in (4, 2)])
        row.append(int(np.searchsorted(curve, curve[-1] * 0.8)) + 1)
        results[label] = row
    random = np.array([results.pop(f"r{i}") for i in range(32)])
    results["random"] = random.mean(axis=0)
    return {"n": n, **{k: np.round(v, 4).tolist() for k, v in results.items()}}


def study(folder):
    out = {}
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as data:
            a, b = data["counts"], data["ink"]
        assert np.all(b <= a)
        all_rows = origins(a)
        keep = discovery(f.with_name(f.stem + "_inklabels.tif"), all_rows)
        out[f.stem] = {
            "mask": compare(a, b, all_rows),
            "filtered": compare(a, b, keep),
        }
        print(f.stem, out[f.stem]["filtered"], flush=True)
    return out


if __name__ == "__main__":
    result = study(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
