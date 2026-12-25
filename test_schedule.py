import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import tifffile as tif

from filtered import discovery
from schedule import cells, origins, permutation, phase_first, villa_order
from compare import compare


class Tests(unittest.TestCase):
    def test_phase_then_unseen(self):
        # For 16 equally weighted windows the first four are a parity class.
        a = np.ones((20, 20), dtype=np.uint16)
        c = np.array([(y * 128, x * 128) for y, x in np.ndindex(4, 4)])
        order = phase_first(a, c)
        self.assertEqual(order[:4].tolist(), [0, 2, 8, 10])
        np.testing.assert_array_equal(np.sort(order), np.arange(16))
        np.testing.assert_array_equal(phase_first(a, c), order)
        left = a.copy()
        def box(i):
            y, x = c[i] // 32
            return np.s_[y+1:y+7, x+1:x+7]
        for step, selected in enumerate(order):
            if step >= 4:
                gain = max(left[box(i)].sum() for i in order[step:])
                self.assertEqual(left[box(selected)].sum(), gain)
            left[box(selected)] = 0
        self.assertTrue(a.all())

    def test_phase_edge_cases(self):
        a = np.zeros((10, 10), dtype=np.uint16)
        self.assertEqual(phase_first(a, []).size, 0)
        for n in (1, 2, 3, 4, 7, 19):
            c = [[128, 128]] * n
            self.assertEqual(sorted(phase_first(a, c)), list(range(n)))
        with self.assertRaises(ValueError):
            phase_first(a, [[0, 32]])

    def test_independent_pixel_counts(self):
        a = np.ones((20, 20), dtype=np.int64)
        c = np.array([(y * 256, x * 256) for y, x in np.ndindex(2, 2)])
        # All four crops have disjoint interiors. The rest is unreachable.
        stats = compare(a, a, c)
        for method in ["random", "hybrid", "phase", "greedy"]:
            self.assertEqual(stats[method], [25, 50, 25, 50, 4])

    def test_ink_gate_matches_direct_slices(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "ink.tif"
            ink = np.zeros((471, 534), dtype=np.uint8)
            ink[255:277, 243:410] = 1
            ink[431:, 521:] = 1
            ink[60, 80] = 1
            tif.imwrite(path, ink, tile=(256, 256))
            c = origins(np.ones((15, 17)))
            keep = []
            for y, x in c:
                patch = ink[y : y + 256, x : x + 256]
                ys, xs = np.nonzero(patch)
                if ys.size and (np.ptp(ys) + 1) * (np.ptp(xs) + 1) >= 0.05 * patch.size:
                    keep.append((y, x))
            np.testing.assert_array_equal(discovery(path, c), keep)

    def test_exact_marginal_gain(self):
        rng = np.random.default_rng(7)
        for _ in range(8):
            a = rng.integers(0, 1025, size=(21, 25))
            c = origins(a)
            order = permutation(a, c)
            np.testing.assert_array_equal(np.sort(order), np.arange(len(c)))
            np.testing.assert_array_equal(order, permutation(a, c))
            # Independent slow oracle, summing ordinary array slices.
            for i in order:

                def region(j):
                    y, x = c[j] // 32
                    return a[y + 1 : y + 7, x + 1 : x + 7]

                self.assertEqual(
                    region(i).sum(), max(region(j).sum() for j in range(len(c)))
                )
                region(i)[:] = 0

    def test_validation_and_boundaries(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            rng = np.random.default_rng(31)
            m, i, v = [
                rng.integers(0, 2, size=(335, 513), dtype=np.uint8) for _ in range(3)
            ]
            for name, arr in zip("miv", (m, i, v)):
                tif.imwrite(root / name, arr, tile=(256, 256), compression="lzw")
            a, b = cells(root / "m", root / "i", root / "v")
            for y, x in np.ndindex(a.shape):
                sel = np.s_[y * 32 : y * 32 + 32, x * 32 : x * 32 + 32]
                good = m[sel] & (1 - v[sel])
                self.assertEqual(a[y, x], good.sum())
                self.assertEqual(b[y, x], (good & i[sel]).sum())
            seg = SimpleNamespace(validation_mask=root / "v", scale=0)
            p = SimpleNamespace(
                is_validation=False,
                is_unlabeled=False,
                supervision_mask_override=None,
                segment=seg,
                bbox=(0, 0, 0, 64, 256, 256),
            )
            with self.assertRaises(ValueError):
                villa_order(root / "m", [p])
            self.assertEqual(villa_order(root / "m", [p], root / "v"), [0])
            self.assertEqual(villa_order(root / "m", [p], root / "v",
                                         start_with_phase=True), [0])
            p.is_validation = True
            with self.assertRaises(ValueError):
                villa_order(root / "m", [p], root / "v")

    def test_uncovered_and_duplicate(self):
        a = np.zeros((10, 10), np.int64)
        self.assertEqual(len(permutation(a, origins(a))), 0)
        a[0, 0] = 5
        self.assertEqual(sorted(permutation(a, [[0, 0], [0, 0]])), [0, 1])
        with self.assertRaises(ValueError):
            permutation(a, [[3, 0]])
        with self.assertRaises(ValueError):
            permutation(a, [[-32, 0]])


if __name__ == "__main__":
    unittest.main()
