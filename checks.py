"""Small tests; no Trade data required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from features import design
from learner import Residual
from stream import TRAIN, VAL, Memory, N, checked_score, dataset, schedule


class Checks(unittest.TestCase):
    def test_ties_and_normalization(self):
        rng = np.random.default_rng(5)
        y = rng.random((5, N)).astype(np.float32)
        p = rng.integers(0, 4, (5, N)).astype(float)
        checked_score(y, p)
        self.assertAlmostEqual(checked_score(y, y)[0], 1.0)
        self.assertAlmostEqual(
            checked_score(y, np.zeros_like(y))[0], checked_score(y, np.ones_like(y))[0]
        )

    def test_guarded_training(self):
        with self.assertRaisesRegex(ValueError, "training prefix"):
            Residual({VAL[0]: None}, VAL[0], 103)
        with self.assertRaisesRegex(ValueError, "training prefix"):
            Residual({t: None for t in range(1991, 2010)}, 2010, 103)

    def test_history(self):
        m = Memory()
        ids = np.array([2, 10, 50])
        y = np.eye(N)[ids]
        for t in TRAIN[:4]:
            m.observe(t, ids, y)
        origin = TRAIN[4]
        prefix = m.history(origin)
        x, b = design(prefix)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((b > 0).all())
        np.testing.assert_allclose(b.sum(1), 1)
        with self.assertRaises(ValueError):
            m.history(origin + 1)
        with self.assertRaises(ValueError):
            m.observe(origin - 1, ids, y)
        m.observe(origin, ids, np.roll(y, 1, axis=1))
        with self.assertRaises(ValueError):
            m.history(origin)
        np.testing.assert_array_equal(prefix[0, ids], y)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            schedule(np.array([2002, 2001]))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.zip"
            p.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dataset(p, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
