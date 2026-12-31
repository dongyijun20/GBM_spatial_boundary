"""Synthetic tests for capture-wide normalization, tile seams, IDs and coordinates."""
import unittest

import numpy as np

from scripts.segmentation import HALO, SIDE, percentiles, segment


class SegmentationTest(unittest.TestCase):
    def test_scaling(self):
        rgb = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
        np.testing.assert_allclose(percentiles(rgb), np.percentile(rgb, [5, 90]))
        with self.assertRaises(ValueError):
            percentiles(np.zeros_like(rgb))

    def test_seam_and_threshold(self):
        # Two seam predictions disagree by two pixels. Keep the stronger one.
        rgb = np.random.default_rng(1).integers(0, 256, (48, SIDE+80, 3), dtype=np.uint8)
        hits = iter([[(20, 10, .40), (SIDE-2, 20, .75)], [(0, 20, .90), (40, 26, .60)]])

        def predict(tile):
            self.assertEqual(tile.shape, (SIDE + 2*HALO, SIDE + 2*HALO, 3))
            self.assertLess(tile.min(), 0)
            self.assertGreater(tile.max(), 1)
            prob = np.zeros((tile.shape[0]//2, tile.shape[1]//2), np.float32)
            for x, y, score in next(hits):
                prob[(y+HALO)//2, (x+HALO)//2] = score
            return prob, np.full((*prob.shape, 32), 5, np.float32)

        result = segment(rgb, predict)
        np.testing.assert_array_equal(result["nucleus_id"], [2, 3])
        np.testing.assert_array_equal(result["point"], [[SIDE, 20], [SIDE+40, 26]])
        np.testing.assert_allclose(result["prob"], [.90, .60])
        self.assertEqual(result["xy"].shape, (2, 32, 2))
        np.testing.assert_allclose(result["xy"][:, 0], [[SIDE+5, 20], [SIDE+45, 26]])

    def test_no_candidates(self):
        def predict(tile):
            return np.zeros((8, 8), np.float32), np.ones((8, 8, 32), np.float32)

        rgb = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        self.assertEqual(segment(rgb, predict)["xy"].shape, (0, 32, 2))


if __name__ == "__main__":
    unittest.main()
