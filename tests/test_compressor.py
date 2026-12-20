"""Tests for the fixed 2-bit compressor.  No torch required.

Run with:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dual_frequency_lzma import CTT2BitResonanceCompressor


def rel_rmse(orig, rec):
    return float(np.sqrt(np.mean((orig - rec) ** 2)) / np.std(orig))


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.comp = CTT2BitResonanceCompressor()

    def test_gaussian_reconstruction_quality(self):
        data = (self.rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
        blob = self.comp.compress(data)
        rec = self.comp.decompress(blob)
        self.assertEqual(rec.shape, data.shape)
        self.assertEqual(rec.dtype, np.float32)
        # The <=0.2.0 code scored relRMSE ~3.43 here (near-constant output).
        self.assertLess(rel_rmse(data, rec), 0.40)
        corr = np.corrcoef(data.ravel(), rec.ravel())[0, 1]
        self.assertGreater(corr, 0.92)
        # Reconstruction must carry the signal's scale, not collapse.
        self.assertGreater(np.std(rec), 0.8 * np.std(data))
        self.assertLess(np.std(rec), 1.2 * np.std(data))
        self.assertGreater(data.nbytes / len(blob), 10.0)

    def test_conv_like_shape(self):
        data = (self.rng.standard_normal((64, 3, 7, 7)) * 0.1).astype(np.float32)
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertEqual(rec.shape, data.shape)
        self.assertLess(rel_rmse(data, rec), 0.42)

    def test_odd_sizes(self):
        for shape in [(1,), (3,), (63,), (65,), (127, 3), (1, 1, 1), (1000,)]:
            data = self.rng.standard_normal(shape).astype(np.float32)
            rec = self.comp.decompress(self.comp.compress(data))
            self.assertEqual(rec.shape, shape)
            if data.size > 100:
                self.assertLess(rel_rmse(data, rec), 0.45)

    def test_scalar_and_empty(self):
        scalar = np.float32(0.375)
        rec = self.comp.decompress(self.comp.compress(scalar))
        self.assertEqual(rec.shape, ())
        empty = np.zeros((0,), dtype=np.float32)
        rec = self.comp.decompress(self.comp.compress(empty))
        self.assertEqual(rec.shape, (0,))

    def test_zeros_exact(self):
        data = np.zeros((128, 128), dtype=np.float32)
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertTrue(np.array_equal(rec, data))

    def test_mixed_zero_and_nonzero_groups(self):
        data = (self.rng.standard_normal((256, 64)) * 0.05).astype(np.float32)
        data[:128] = 0.0
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertTrue(np.all(rec[:128] == 0.0))
        self.assertLess(rel_rmse(data[128:], rec[128:]), 0.40)

    def test_constant_tensor(self):
        data = np.full((64, 64), 0.25, dtype=np.float32)
        rec = self.comp.decompress(self.comp.compress(data))
        # A constant group lands on one centroid with a fitted scale,
        # so reconstruction is close but not claimed exact.
        self.assertLess(float(np.max(np.abs(rec - data))), 0.05)

    def test_outliers_do_not_destroy_reconstruction(self):
        data = (self.rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
        idx = self.rng.choice(data.size, 200, replace=False)
        data.ravel()[idx] *= 20.0
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertLess(rel_rmse(data, rec), 0.65)
        corr = np.corrcoef(data.ravel(), rec.ravel())[0, 1]
        self.assertGreater(corr, 0.80)

    def test_group_size_option(self):
        data = (self.rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
        small = CTT2BitResonanceCompressor(group_size=32)
        large = CTT2BitResonanceCompressor(group_size=256)
        rec_small = small.decompress(small.compress(data))
        rec_large = large.decompress(large.compress(data))
        self.assertLess(rel_rmse(data, rec_small), rel_rmse(data, rec_large))

    def test_rejects_unsupported_bits(self):
        with self.assertRaises(ValueError):
            CTT2BitResonanceCompressor(target_bits=4)

    def test_rejects_non_finite(self):
        data = np.array([1.0, np.nan], dtype=np.float32)
        with self.assertRaises(ValueError):
            self.comp.compress(data)

    def test_rejects_foreign_payload(self):
        with self.assertRaises(ValueError):
            self.comp.decompress(b"not a ctt2 stream at all........")


if __name__ == "__main__":
    unittest.main()
