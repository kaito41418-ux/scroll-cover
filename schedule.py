"""A training-only patch permutation. No model scores or ink labels required."""

import heapq

import numpy as np

from masks import CELL, cells


def origins(counts):
    """Top-left of each occupied 128 px cell. Units of output are pixels."""
    h, w = counts.shape
    a = np.pad(counts, ((0, -h % 4), (0, -w % 4)))
    return np.argwhere(a.reshape(a.shape[0] // 4, 4, -1, 4).any(axis=(1, 3))) * 128


def footprints(counts, coords, margin):
    coord = np.asarray(coords)
    if (
        coord.ndim != 2
        or coord.shape[1] != 2
        or (coord < 0).any()
        or (coord % CELL).any()
    ):
        raise ValueError("origins must be nonnegative (y,x) pixel pairs aligned to 32")
    if margin not in (0, 32, 64, 96):
        raise ValueError("invalid margin")
    r = margin // CELL
    out = []
    for y, x in coord.astype(int) // CELL:
        dy, dx = np.nonzero(counts[y + r : y + 8 - r, x + r : x + 8 - r])
        out.append((dy + y + r) * counts.shape[1] + dx + x + r)
    return out


def permutation(counts, coords, seed=42, margin=32):
    """Lazy greedy maximum coverage, plus a reshuffle of the unused tail."""
    rng = np.random.default_rng(seed)
    pieces = footprints(counts, coords, margin)
    left = counts.ravel().astype(np.int64, copy=True)
    todo = [
        (-int(left[p].sum()), rank, int(i))
        for rank, i in enumerate(rng.permutation(len(pieces)))
        for p in [pieces[i]]
    ]
    heapq.heapify(todo)
    order = []
    while todo:
        neg, rank, i = heapq.heappop(todo)
        gain = int(left[pieces[i]].sum())
        if gain == 0:
            # This crop cannot add coverage now or later. Save it for the tail.
            continue
        if gain != -neg:
            heapq.heappush(todo, (-gain, rank, i))
            continue
        order.append(i)
        left[pieces[i]] = 0
    used = np.zeros(len(pieces), bool)
    used[order] = True
    return np.r_[np.asarray(order, dtype=int), rng.permutation(np.flatnonzero(~used))]


def phase_first(counts, coords, seed=42, margin=32):
    """Use the phase order for the first quarter, then cover remaining gaps.

    The 128-pixel grid has four parity classes. Within each class the
    256-pixel windows do not overlap. Preserve every input row, including
    repeated coordinates, and apply the original greedy rule to the tail.
    """
    c = np.asarray(coords)
    if not c.size and not len(c):
        return np.empty(0, dtype=int)
    pieces = footprints(counts, c, margin)
    if (c % 128).any():
        raise ValueError("phase_first requires a 128-pixel grid")
    budget = len(c) // 4
    if not budget:
        return permutation(counts, c, seed, margin)
    weights = np.array([int(counts.ravel()[p].sum()) for p in pieces])
    y, x = (c.astype(np.int64) // 128).T
    groups = (y % 2) * 2 + x % 2
    phases = np.argsort(-np.bincount(groups, weights=weights), kind="stable")
    dense = np.argsort(-weights, kind="stable")
    first = np.concatenate([dense[groups[dense] == g] for g in phases])[:budget]
    left = counts.copy(order="C")
    left.ravel()[np.concatenate([pieces[i] for i in first])] = 0
    rest = np.setdiff1d(np.arange(len(c)), first)
    tail = permutation(left, c[rest], seed, margin)
    return np.r_[first, rest[tail]]


def villa_order(mask, patches, exclude=None, seed=42, *, start_with_phase=False):
    """Indices for one already-filtered training segment, native scale."""
    rows = list(patches)
    if not rows:
        return []
    coords = []
    for p in rows:
        if (
            p.segment is not rows[0].segment
            or p.is_validation
            or p.is_unlabeled
            or p.supervision_mask_override is not None
            or str(p.segment.scale) != "0"
        ):
            raise ValueError("pass one training segment at a time")
        _, y, x, _, y1, x1 = p.bbox
        if y1 - y != 256 or x1 - x != 256:
            raise ValueError("expected 256 by 256 flat crops")
        coords.append((y, x))
    if getattr(rows[0].segment, "validation_mask", None) is not None and not exclude:
        raise ValueError("supply the matching validation exclusion TIFF")
    a, _ = cells(mask, exclude=exclude)
    order = phase_first if start_with_phase else permutation
    return order(a, coords, seed).tolist()


if __name__ == "__main__":
    import argparse
    import csv

    parser = argparse.ArgumentParser()
    parser.add_argument("mask")
    parser.add_argument("out")
    parser.add_argument("--exclude")
    parser.add_argument(
        "--coords", help="CSV, two columns y,x without header, native pixels"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase-first", action="store_true",
                        help="start with a quarter in phase order (128 px grid)")
    args = parser.parse_args()
    a, _ = cells(args.mask, exclude=args.exclude)
    c = (
        origins(a)
        if not args.coords
        else np.loadtxt(args.coords, delimiter=",", dtype=int, ndmin=2)
    )
    order = phase_first if args.phase_first else permutation
    idx = order(a, c, args.seed)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset_index", "y", "x"])
        w.writerows((i, *c[i]) for i in idx)
