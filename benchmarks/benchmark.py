"""Honest benchmark: 0.4.0 vs 0.3.0 algorithm vs plain baselines.

Run:  python3 benchmarks/benchmark.py
Seed 7, float32 inputs, ratio versus raw float32 bytes.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dual_frequency_lzma import CTTCompressor  # noqa: E402


def metrics(orig, rec, nbytes):
    o = orig.ravel().astype(np.float64)
    r = rec.ravel().astype(np.float64)
    rel = np.sqrt(np.mean((o - r) ** 2)) / np.sqrt(np.mean(o ** 2))
    corr = np.corrcoef(o, r)[0, 1] if np.std(r) > 0 else 0.0
    return orig.nbytes / nbytes, corr, rel


def pack2(codes):
    codes = codes.ravel()
    pad = (-len(codes)) % 4
    if pad:
        codes = np.pad(codes, (0, pad))
    return ((codes[0::4] << 6) | (codes[1::4] << 4)
            | (codes[2::4] << 2) | codes[3::4]).astype(np.uint8).tobytes()


def baseline_030(data):
    """The 0.3.0 algorithm: groups of 64, Gaussian Lloyd-Max centroids,
    fitted per-group scale stored float16, packed codes + LZMA."""
    import lzma
    cent = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
    thr = np.array([-0.9816, 0.0, 0.9816], dtype=np.float32)
    flat = data.ravel()
    group = 64
    n_groups = (len(flat) + group - 1) // group
    padded = np.pad(flat, (0, n_groups * group - len(flat))).reshape(n_groups, group)
    scales = np.sqrt(np.mean(padded.astype(np.float64) ** 2, axis=1))
    scales = np.where(scales > 0, scales, 1.0)
    codes = np.zeros((n_groups, group), dtype=np.uint8)
    for _ in range(3):
        codes = np.digitize(padded / scales[:, None].astype(np.float32),
                            thr).astype(np.uint8)
        chosen = cent[codes].astype(np.float64)
        denom = np.sum(chosen ** 2, axis=1)
        numer = np.sum(padded.astype(np.float64) * chosen, axis=1)
        fitted = np.where(denom > 0, numer / np.maximum(denom, 1e-12), scales)
        scales = np.where(fitted > 0, fitted, scales)
    codes = np.digitize(padded / scales[:, None].astype(np.float32),
                        thr).astype(np.uint8)
    scales = np.where(np.all(padded == 0, axis=1), 0.0, scales)
    payload = scales.astype("<f2").tobytes() + pack2(codes.ravel()[:len(flat)])
    size = len(lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME)) + 32
    rec = (cent[codes] * scales[:, None].astype(np.float32)).ravel()[:len(flat)]
    return metrics(data, rec.reshape(data.shape), size)


def baseline_per_tensor(data, bits=2):
    import lzma
    flat = data.ravel().astype(np.float64)
    lo, hi = np.percentile(flat, [0.1, 99.9])
    levels = 1 << bits
    step = (hi - lo) / (levels - 1)
    codes = np.clip(np.round((flat - lo) / step), 0, levels - 1).astype(np.uint8)
    rec = (lo + codes * step).reshape(data.shape)
    bit_rows = np.unpackbits(codes[:, None], axis=1)[:, 8 - bits:]
    size = len(lzma.compress(np.packbits(bit_rows.ravel()).tobytes(),
                             preset=6)) + 16
    return metrics(data, rec, size)


def baseline_affine(data, bits=2, group=64):
    import lzma
    flat = data.ravel().astype(np.float64)
    n_groups = (len(flat) + group - 1) // group
    padded = np.pad(flat, (0, n_groups * group - len(flat))).reshape(n_groups, group)
    lo = padded.min(1, keepdims=True)
    hi = padded.max(1, keepdims=True)
    levels = 1 << bits
    step = np.where(hi > lo, (hi - lo) / (levels - 1), 1)
    codes = np.clip(np.round((padded - lo) / step), 0, levels - 1).astype(np.uint8)
    rec = (lo + codes * step).ravel()[:len(flat)].reshape(data.shape)
    bit_rows = np.unpackbits(codes.ravel()[:len(flat)][:, None], axis=1)[:, 8 - bits:]
    payload = (lo.astype("<f2").tobytes() + hi.astype("<f2").tobytes()
               + np.packbits(bit_rows.ravel()).tobytes())
    return metrics(data, rec, len(lzma.compress(payload, preset=6)))


def datasets():
    rng = np.random.default_rng(7)
    ds = {}
    ds["Gaussian 512x512"] = (rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
    ds["Laplace 512x512"] = rng.laplace(0, 0.035, (512, 512)).astype(np.float32)
    x = (rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
    idx = rng.choice(x.size, 262, replace=False)
    x.ravel()[idx] *= 20
    ds["Gaussian + 0.1% outliers x20"] = x
    a = rng.standard_normal((512, 16))
    b = rng.standard_normal((16, 512))
    ds["Low-rank(16) + noise"] = ((a @ b) / 16 * 0.05
                                  + rng.standard_normal((512, 512)) * 0.01).astype(np.float32)
    ds["Biased (mean 0.03, sd 0.02)"] = (0.03 + rng.standard_normal((512, 512)) * 0.02).astype(np.float32)
    s = (rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
    s[rng.random(s.shape) < 0.9] = 0
    ds["Sparse 90% zeros"] = s
    return ds


def main():
    for name, data in datasets().items():
        print(f"\n{name}")
        rows = [
            ("plain per-tensor 2-bit", baseline_per_tensor(data, 2)),
            ("per-group affine 2-bit", baseline_affine(data, 2)),
            ("per-group affine 4-bit", baseline_affine(data, 4)),
            ("0.3.0 algorithm 2-bit", baseline_030(data)),
        ]
        for bits in (2, 3, 4):
            comp = CTTCompressor(bits=bits)
            blob, stats = comp.compress_with_stats(data)
            rows.append((f"0.4.0 {bits}-bit auto",
                         (stats["ratio"], stats["correlation"],
                          stats["relative_rmse"])))
        for label, (ratio, corr, rel) in rows:
            print(f"  {label:26s} {ratio:6.2f}x  corr {corr:.4f}  relRMSE {rel:.4f}")


if __name__ == "__main__":
    main()
