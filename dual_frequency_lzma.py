#!/usr/bin/env python3
"""CTT 2-bit weight compressor.

A correct, honest 2-bit quantizer for neural-network weight tensors.

How it works
------------
The flattened tensor is split into groups of ``group_size`` values
(default 64).  Each group is represented by four reconstruction levels:
the Lloyd-Max optimal centroids for a unit-variance Gaussian,
``[-1.5104, -0.4528, 0.4528, 1.5104]``, multiplied by a per-group scale.
The scale is fitted to the group by alternating assignment and
least-squares scale updates (three iterations), which measurably beats
using the group RMS or abs-max directly.  The 2-bit codes are packed
four per byte, the per-group scales are stored as float16, and the whole
payload is LZMA-compressed behind a small binary header (no pickle).

What this replaces
------------------
Versions up to 0.2.0 applied a "dual-frequency" transform built from
``arcsin(x) + arccos(x)``, which is identically ``pi/2`` for every ``x``,
so the transform was a constant plus a ~0.00025*x term, and the inverse
collapsed reconstructions to a near-constant (relative RMSE ~3.4 on
Gaussian weights, despite a superficially healthy correlation of ~0.85).
That transform and its constants have been removed; they did no work.
The compressed format therefore changes in 0.3.0 and old payloads are
not readable by this version (they also used pickle, which is unsafe to
load from untrusted sources).

Honest limits
-------------
2-bit quantization is lossy.  On Gaussian-distributed weights this
compressor reconstructs with relative RMSE around 0.33 at roughly
15x compression versus float32 (see README for measured numbers).
Whether a given model survives that error is model-dependent and must
be measured on the model itself; correlation alone does not tell you.
"""

from __future__ import annotations

import lzma
import struct

import numpy as np

__all__ = ["CTT2BitResonanceCompressor"]

_MAGIC = b"CTT2"
_FORMAT_VERSION = 1
# Header: magic, version, ndim, reserved, group_size, element count,
# then one uint64 per dimension.
_HEADER = struct.Struct("<4sBBHIQ")

# Lloyd-Max centroids/thresholds for a unit-variance Gaussian, 2 bits.
_CENTROIDS = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
_THRESHOLDS = np.array([-0.9816, 0.0, 0.9816], dtype=np.float32)


def _as_float32_array(data) -> np.ndarray:
    """Accept a numpy array, array-like, or a torch tensor (duck-typed,
    so torch is not a dependency of this module)."""
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
    return np.asarray(data, dtype=np.float32)


def _pack_codes(codes: np.ndarray) -> bytes:
    """Pack 2-bit codes four per byte, most-significant first."""
    pad = (-len(codes)) % 4
    if pad:
        codes = np.pad(codes, (0, pad))
    packed = (
        (codes[0::4] << 6) | (codes[1::4] << 4) | (codes[2::4] << 2) | codes[3::4]
    ).astype(np.uint8)
    return packed.tobytes()


def _unpack_codes(raw: bytes, count: int) -> np.ndarray:
    packed = np.frombuffer(raw, dtype=np.uint8)
    codes = np.empty(len(packed) * 4, dtype=np.uint8)
    codes[0::4] = (packed >> 6) & 0x03
    codes[1::4] = (packed >> 4) & 0x03
    codes[2::4] = (packed >> 2) & 0x03
    codes[3::4] = packed & 0x03
    return codes[:count]


class CTT2BitResonanceCompressor:
    """2-bit per-group quantizer with fitted scales and LZMA packing.

    Parameters
    ----------
    target_bits:
        Only 2 is supported; anything else raises ``ValueError`` rather
        than silently producing a different format.
    group_size:
        Number of consecutive flattened values sharing one scale.
        Smaller groups reconstruct better and compress worse
        (one float16 scale per group).  64 is the measured default.
    """

    def __init__(self, target_bits: int = 2, group_size: int = 64):
        if target_bits != 2:
            raise ValueError(
                f"only target_bits=2 is supported, got {target_bits!r}"
            )
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size!r}")
        self.bits = target_bits
        self.group_size = int(group_size)

    # ------------------------------------------------------------------
    def compress(self, data) -> bytes:
        """Compress a float tensor/array to bytes."""
        arr = _as_float32_array(data)
        if not np.all(np.isfinite(arr)):
            raise ValueError("input contains NaN or infinite values")
        shape = arr.shape
        flat = arr.ravel()
        n = flat.size
        group = self.group_size
        n_groups = (n + group - 1) // group if n else 0

        if n:
            padded = np.pad(flat, (0, n_groups * group - n)).reshape(n_groups, group)
            scales = np.sqrt(np.mean(padded.astype(np.float64) ** 2, axis=1))
            scales = np.where(scales > 0, scales, 1.0)
            codes = np.zeros((n_groups, group), dtype=np.uint8)
            for _ in range(3):
                codes = np.digitize(
                    padded / scales[:, None].astype(np.float32), _THRESHOLDS
                ).astype(np.uint8)
                chosen = _CENTROIDS[codes].astype(np.float64)
                denom = np.sum(chosen * chosen, axis=1)
                numer = np.sum(padded.astype(np.float64) * chosen, axis=1)
                fitted = np.where(denom > 0, numer / np.maximum(denom, 1e-12), scales)
                scales = np.where(fitted > 0, fitted, scales)
            codes = np.digitize(
                padded / scales[:, None].astype(np.float32), _THRESHOLDS
            ).astype(np.uint8)
            # Zero groups must reconstruct as exactly zero.
            zero_groups = np.all(padded == 0, axis=1)
            scales = np.where(zero_groups, 0.0, scales)
            payload = scales.astype("<f2").tobytes() + _pack_codes(
                codes.ravel()[:n]
            )
        else:
            payload = b""

        header = _HEADER.pack(
            _MAGIC, _FORMAT_VERSION, len(shape), 0, group, n
        ) + b"".join(struct.pack("<Q", dim) for dim in shape)
        return header + lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME)

    # ------------------------------------------------------------------
    def decompress(self, compressed_data: bytes) -> np.ndarray:
        """Decompress bytes produced by :meth:`compress` to float32."""
        if len(compressed_data) < _HEADER.size:
            raise ValueError("payload too short to be a CTT2 stream")
        magic, version, ndim, _reserved, group, n = _HEADER.unpack_from(
            compressed_data
        )
        if magic != _MAGIC:
            raise ValueError(
                "not a CTT2 stream (payloads from <=0.2.0 used a broken "
                "transform and pickle, and are not readable by this version)"
            )
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported CTT2 format version {version}")
        offset = _HEADER.size
        shape = []
        for _ in range(ndim):
            (dim,) = struct.unpack_from("<Q", compressed_data, offset)
            offset += 8
            shape.append(dim)
        if int(np.prod(shape, dtype=np.int64)) != n and not (ndim == 0 and n == 1):
            raise ValueError("header shape does not match element count")

        payload = lzma.decompress(compressed_data[offset:])
        if n == 0:
            return np.zeros(shape, dtype=np.float32)
        n_groups = (n + group - 1) // group
        scale_bytes = n_groups * 2
        if len(payload) < scale_bytes:
            raise ValueError("truncated CTT2 payload")
        scales = (
            np.frombuffer(payload[:scale_bytes], dtype="<f2")
            .astype(np.float32)
            .reshape(n_groups, 1)
        )
        codes = _unpack_codes(payload[scale_bytes:], n)
        codes = np.pad(codes, (0, n_groups * group - n)).reshape(n_groups, group)
        rec = (_CENTROIDS[codes] * scales).ravel()[:n]
        return rec.reshape(shape).astype(np.float32)
