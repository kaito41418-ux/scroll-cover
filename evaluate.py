"""Compare equal crop budgets on the same candidate pool. No CT data needed."""

import json
import sys
from pathlib import Path

import numpy as np

from schedule import footprints, origins, permutation


def evaluate(a, b, c):
    f = footprints(a, c, 32)
    w = np.asarray([a.ravel()[p].sum() for p in f])
    dense = np.argsort(-w, kind="stable")
    groups = ((c[:, 0] // 128) % 2) * 2 + (c[:, 1] // 128) % 2
    phases = np.argsort(-np.bincount(groups, weights=w))
    parity = np.concatenate([dense[groups[dense] == i] for i in phases])
    orders = {"dense": dense, "phase": parity, "cover": permutation(a, c)}
    rng = np.random.default_rng(42)
    orders.update({f"r{i}": rng.permutation(len(c)) for i in range(32)})
    n = len(c)
    result = {k: {} for k in orders}
    for m in (32, 0):
        pieces = f if m == 32 else footprints(a, c, 0)
        pixels, back = np.unique(np.concatenate(pieces), return_inverse=True)
        ids = np.repeat(np.arange(n), list(map(len, pieces)))
        for method, idx in orders.items():
            assert np.array_equal(np.sort(idx), np.arange(n))
            first = np.full(len(pixels), n)
            np.minimum.at(first, back, np.argsort(idx)[ids])
            for channel, grid in [("supervised", a), ("positive", b)]:
                weight = grid.ravel()[pixels]
                curve = np.cumsum(np.bincount(first, weights=weight, minlength=n))
                denom = weight.sum()
                assert curve[-1] == denom and denom > 0
                result[method][channel + str(m)] = [
                    round(float(curve[max(0, n // d - 1)] / denom) * 100, 3)
                    for d in (4, 2)
                ] + [int(np.searchsorted(curve, denom * 0.95)) + 1, int(denom)]
    for metric in result["cover"]:
        values = np.array([result[f"r{i}"][metric] for i in range(32)])
        result.setdefault("random", {})[metric] = np.round(
            values.mean(axis=0), 3
        ).tolist()
        result.setdefault("random_sd", {})[metric] = np.round(
            values.std(axis=0), 3
        ).tolist()
    return {
        "n": n,
        **{
            key: result[key]
            for key in ("random", "random_sd", "dense", "phase", "cover")
        },
    }


if __name__ == "__main__":
    results = {}
    for path in sorted(Path(sys.argv[1]).glob("*.npz")):
        with np.load(path) as data:
            a, b = data["counts"], data["ink"]
            r = evaluate(a, b, origins(a))
            results[path.stem] = r
            print(
                path.stem,
                r["n"],
                [
                    (k, r[k]["positive32"][:3])
                    for k in ("random", "dense", "phase", "cover")
                ],
                flush=True,
            )
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
