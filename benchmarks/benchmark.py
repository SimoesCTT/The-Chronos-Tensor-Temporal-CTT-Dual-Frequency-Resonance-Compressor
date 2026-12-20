#!/usr/bin/env python3
"""Honest benchmark: fixed compressor vs plain per-tensor 2-bit baseline.

No torch required.  Run:  python3 benchmarks/benchmark.py

The baseline is the obvious thing a reader would compare against:
one percentile scale for the whole tensor, uniform 4-level quantization,
same 2-bit packing, same LZMA.  It compresses further because its code
distribution has lower entropy, and reconstructs far worse.  Both
numbers matter; correlation alone is not a quality metric (the broken
<=0.2.0 code scored correlation 0.85 while reconstructing a constant).
"""

import lzma
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dual_frequency_lzma import CTT2BitResonanceCompressor


def plain_per_tensor_2bit(data):
    flat = data.ravel()
    scale = np.percentile(np.abs(flat), 99.9)
    norm = np.clip(flat / scale, -1.0, 1.0)
    codes = np.round((norm + 1.0) / 2.0 * 3).astype(np.uint8)
    rec = ((codes.astype(np.float32) / 3.0 * 2.0 - 1.0) * scale).reshape(data.shape)
    pad = (-len(codes)) % 4
    padded = np.pad(codes, (0, pad))
    packed = (
        (padded[0::4] << 6) | (padded[1::4] << 4) | (padded[2::4] << 2) | padded[3::4]
    ).astype(np.uint8)
    blob = lzma.compress(packed.tobytes(), preset=9 | lzma.PRESET_EXTREME)
    return rec, blob


def metrics(orig, rec, blob):
    ratio = orig.nbytes / len(blob)
    corr = float(np.corrcoef(orig.ravel(), rec.ravel())[0, 1])
    rel = float(np.sqrt(np.mean((orig - rec) ** 2)) / np.std(orig))
    return ratio, corr, rel


def main():
    rng = np.random.default_rng(7)
    datasets = {
        "Gaussian 512x512 (sigma=0.05)": (
            rng.standard_normal((512, 512)) * 0.05
        ).astype(np.float32),
        "Conv-like 64x3x7x7 (sigma=0.1)": (
            rng.standard_normal((64, 3, 7, 7)) * 0.1
        ).astype(np.float32),
    }
    outliers = (rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
    idx = rng.choice(outliers.size, 200, replace=False)
    outliers.ravel()[idx] *= 20.0
    datasets["Gaussian + 200 outliers x20"] = outliers
    datasets["Laplace 512x512 (b=0.035)"] = rng.laplace(
        0, 0.035, (512, 512)
    ).astype(np.float32)

    comp = CTT2BitResonanceCompressor()
    print(f"{'dataset':38s} {'method':22s} {'ratio':>7s} {'corr':>7s} {'relRMSE':>8s}")
    for name, data in datasets.items():
        blob = comp.compress(data)
        rec = comp.decompress(blob)
        r, c, e = metrics(data, rec, blob)
        print(f"{name:38s} {'this compressor':22s} {r:6.2f}x {c:7.4f} {e:8.4f}")
        rec_b, blob_b = plain_per_tensor_2bit(data)
        r, c, e = metrics(data, rec_b, blob_b)
        print(f"{'':38s} {'plain per-tensor 2-bit':22s} {r:6.2f}x {c:7.4f} {e:8.4f}")


if __name__ == "__main__":
    main()
