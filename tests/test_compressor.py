"""Tests for the CTT weight compressor 0.4.0.  No torch required.

Run with:  python3 -m unittest discover -s tests -v
"""

import json
import lzma
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dual_frequency_lzma import (
    CTT2BitResonanceCompressor,
    CTTCompressor,
    compress_file,
    decompress_file,
    main,
)


def rel_rmse(orig, rec):
    denom = np.sqrt(np.mean(orig.astype(np.float64) ** 2))
    return float(np.sqrt(np.mean((orig.astype(np.float64) - rec.astype(np.float64)) ** 2)) / denom)


def plain_per_tensor_2bit(data):
    flat = data.ravel().astype(np.float64)
    lo, hi = np.percentile(flat, [0.1, 99.9])
    step = (hi - lo) / 3
    codes = np.clip(np.round((flat - lo) / step), 0, 3)
    return (lo + codes * step).reshape(data.shape)


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.comp = CTTCompressor()

    def test_gaussian_quality_and_ratio(self):
        data = (self.rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
        blob, stats = self.comp.compress_with_stats(data)
        rec = self.comp.decompress(blob)
        self.assertEqual(rec.shape, data.shape)
        self.assertEqual(rec.dtype, np.float32)
        self.assertLess(stats["relative_rmse"], 0.34)
        self.assertGreater(stats["correlation"], 0.94)
        self.assertGreater(stats["ratio"], 14.0)
        # Reconstruction must carry the signal's scale, not collapse
        # (the <=0.2.0 failure mode).
        self.assertGreater(np.std(rec), 0.8 * np.std(data))
        self.assertLess(np.std(rec), 1.2 * np.std(data))

    def test_bits_modes_improve_monotonically(self):
        data = (self.rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
        errors = []
        for bits in (2, 3, 4):
            comp = CTTCompressor(bits=bits)
            rec = comp.decompress(comp.compress(data))
            errors.append(rel_rmse(data, rec))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[2], 0.11)

    def test_outliers_beat_plain_2bit_and_030(self):
        data = (self.rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
        idx = self.rng.choice(data.size, 262, replace=False)
        data.ravel()[idx] *= 20.0
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertLess(rel_rmse(data, rec), 0.32)
        self.assertLess(rel_rmse(data, rec),
                        rel_rmse(data, plain_per_tensor_2bit(data)) / 2)

    def test_laplace_heavy_tail(self):
        data = self.rng.laplace(0, 0.035, (512, 512)).astype(np.float32)
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertLess(rel_rmse(data, rec), 0.36)

    def test_biased_tensor(self):
        data = (0.03 + self.rng.standard_normal((512, 512)) * 0.02).astype(np.float32)
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertLess(rel_rmse(data, rec), 0.22)

    def test_sparse_tensor(self):
        data = (self.rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
        data[self.rng.random(data.shape) < 0.9] = 0
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertLess(rel_rmse(data, rec), 0.35)

    def test_shapes_and_dtypes(self):
        for shape in [(1,), (3,), (63,), (65,), (127, 3), (1, 1, 1),
                      (1000,), (64, 3, 7, 7), (0,), (0, 5)]:
            data = self.rng.standard_normal(shape).astype(np.float32)
            rec = self.comp.decompress(self.comp.compress(data))
            self.assertEqual(rec.shape, shape)
        for dtype in (np.float16, np.float32, np.float64, np.int32, np.int64):
            data = (self.rng.standard_normal((128, 128)) * 10).astype(dtype)
            rec = self.comp.decompress(self.comp.compress(data))
            self.assertEqual(rec.shape, data.shape)
        # non-contiguous input
        data = (self.rng.standard_normal((256, 256)) * 0.05).astype(np.float32)[::2]
        rec = self.comp.decompress(self.comp.compress(data))
        self.assertEqual(rec.shape, data.shape)
        self.assertLess(rel_rmse(data, rec), 0.40)

    def test_scalar_empty_zeros_constant(self):
        rec = self.comp.decompress(self.comp.compress(np.float32(0.375)))
        self.assertEqual(rec.shape, ())
        zeros = np.zeros((128, 128), dtype=np.float32)
        self.assertTrue(np.array_equal(
            self.comp.decompress(self.comp.compress(zeros)), zeros))
        const = np.full((64, 64), 0.25, dtype=np.float32)
        rec = self.comp.decompress(self.comp.compress(const))
        self.assertLess(float(np.max(np.abs(rec - const))), 0.01)

    def test_huge_and_tiny_scales(self):
        for scale in (1e30, 1e5, 1e-8, 1e-30):
            data = (self.rng.standard_normal((128, 128)) * scale).astype(np.float32)
            rec = self.comp.decompress(self.comp.compress(data))
            self.assertTrue(np.all(np.isfinite(rec)))
            self.assertLess(rel_rmse(data, rec), 0.40)

    def test_forced_modes(self):
        data = (self.rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
        for kwargs in ({"rotation": True}, {"rotation": False},
                       {"center": True}, {"outlier_fraction": 0.01},
                       {"outlier_fraction": 0}, {"entropy": "packed"},
                       {"entropy": "rans"}, {"group_size": 32},
                       {"group_size": 128}, {"group_size": 48}):
            comp = CTTCompressor(**kwargs)
            rec = comp.decompress(comp.compress(data))
            self.assertLess(rel_rmse(data, rec), 0.42, kwargs)

    def test_old_class_name_and_target_bits(self):
        data = (self.rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
        for bits in (2, 3, 4):
            comp = CTT2BitResonanceCompressor(target_bits=bits)
            rec = comp.decompress(comp.compress(data))
            self.assertEqual(rec.shape, data.shape)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            CTTCompressor(bits=5)
        with self.assertRaises(ValueError):
            CTTCompressor(group_size=0)
        with self.assertRaises(ValueError):
            CTTCompressor(rotation=True, group_size=48)
        with self.assertRaises(ValueError):
            self.comp.compress(np.array([1.0, np.nan], dtype=np.float32))
        with self.assertRaises(ValueError):
            self.comp.compress(np.array([1.0, np.inf], dtype=np.float32))
        with self.assertRaises(ValueError):
            self.comp.compress(np.array([1 + 2j]))
        with self.assertRaises(ValueError):
            self.comp.compress(np.array(["a", "b"]))
        with self.assertRaises(ValueError):
            self.comp.decompress(b"not a ctt2 stream at all........")
        blob = self.comp.compress(
            (self.rng.standard_normal((64, 64)) * 0.05).astype(np.float32))
        with self.assertRaises(ValueError):
            self.comp.decompress(blob[:20])
        with self.assertRaises(ValueError):
            self.comp.decompress(blob[:-5] + b"\x00" * 5)


class V1CompatibilityTests(unittest.TestCase):
    def test_030_payload_decodes(self):
        # Build a format-v1 payload exactly as 0.3.0 specified it:
        # header, float16 scales, 2-bit packed codes, LZMA.
        rng = np.random.default_rng(3)
        data = (rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
        centroids = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
        thresholds = np.array([-0.9816, 0.0, 0.9816], dtype=np.float32)
        flat = data.ravel()
        group = 64
        n_groups = (len(flat) + group - 1) // group
        padded = np.pad(flat, (0, n_groups * group - len(flat))).reshape(n_groups, group)
        scales = np.sqrt(np.mean(padded.astype(np.float64) ** 2, axis=1))
        codes = np.digitize(padded / scales[:, None].astype(np.float32),
                            thresholds).astype(np.uint8)
        packed = ((codes.ravel()[0::4] << 6) | (codes.ravel()[1::4] << 4)
                  | (codes.ravel()[2::4] << 2) | codes.ravel()[3::4]).astype(np.uint8)
        payload = scales.astype("<f2").tobytes() + packed.tobytes()
        header = struct.pack("<4sBBHIQ", b"CTT2", 1, 2, 0, group, len(flat))
        header += struct.pack("<Q", 128) + struct.pack("<Q", 128)
        blob = header + lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME)
        rec = CTTCompressor().decompress(blob)
        self.assertEqual(rec.shape, data.shape)
        self.assertLess(rel_rmse(data, rec), 0.40)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def test_npz_round_trip(self):
        weights = {
            "layer.weight": (self.rng.standard_normal((256, 128)) * 0.05).astype(np.float32),
            "layer.bias": (self.rng.standard_normal(128) * 0.01).astype(np.float32),
            "steps": np.array([100], dtype=np.int64),
        }
        src = os.path.join(self.dir, "model.npz")
        ctt = os.path.join(self.dir, "model.ctt")
        out = os.path.join(self.dir, "model_out.npz")
        np.savez(src, **weights)
        report = compress_file(src, ctt, bits=4)
        self.assertEqual(len(report), 3)
        decompress_file(ctt, out)
        with np.load(out) as z:
            self.assertLess(rel_rmse(weights["layer.weight"], z["layer.weight"]), 0.12)
            self.assertTrue(np.array_equal(z["steps"], weights["steps"]))

    def test_npy_and_cli(self):
        data = (self.rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
        src = os.path.join(self.dir, "w.npy")
        ctt = os.path.join(self.dir, "w.ctt")
        out = os.path.join(self.dir, "w_out.npy")
        np.save(src, data)
        self.assertEqual(main(["compress", src, ctt, "--bits", "3"]), 0)
        self.assertEqual(main(["decompress", ctt, out]), 0)
        self.assertLess(rel_rmse(data, np.load(out)), 0.22)

    def test_safetensors_round_trip(self):
        weights = {
            "a.weight": (self.rng.standard_normal((128, 64)) * 0.05).astype(np.float32),
            "b.weight": (self.rng.standard_normal((64, 64)) * 0.05).astype(np.float32),
        }
        # write a minimal safetensors file by hand (F32 + one BF16 tensor)
        header, body = {}, bytearray()
        for name, arr in weights.items():
            header[name] = {"dtype": "F32", "shape": list(arr.shape),
                            "data_offsets": [len(body), len(body) + arr.nbytes]}
            body += arr.tobytes()
        bf = weights["b.weight"].view(np.uint32) >> 16
        header["c.weight"] = {"dtype": "BF16", "shape": [64, 64],
                              "data_offsets": [len(body), len(body) + bf.nbytes]}
        body += bf.astype("<u2").tobytes()
        header["__metadata__"] = {"format": "pt"}
        hj = json.dumps(header).encode()
        src = os.path.join(self.dir, "model.safetensors")
        with open(src, "wb") as fh:
            fh.write(struct.pack("<Q", len(hj)))
            fh.write(hj)
            fh.write(body)
        ctt = os.path.join(self.dir, "model.ctt")
        out = os.path.join(self.dir, "model_out.safetensors")
        report = compress_file(src, ctt, bits=2)
        self.assertEqual(len(report), 3)
        names = decompress_file(ctt, out)
        self.assertEqual(sorted(names), ["a.weight", "b.weight", "c.weight"])
        self.assertTrue(os.path.getsize(out) > 0)


if __name__ == "__main__":
    unittest.main()
