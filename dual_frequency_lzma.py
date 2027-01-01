#!/usr/bin/env python3
"""CTT weight compressor, version 0.4.0.

A correct, honest low-bit quantizer for neural-network weight tensors,
in pure NumPy (no torch dependency).  It supports 2, 3 and 4 bits per
weight and, in its default ``auto`` mode, tries several measured
techniques on a sample of the tensor and keeps whichever gives the best
rate/distortion trade-off for that tensor:

* per-group fitted scales with a per-tensor fitted codebook
  (Lloyd iterations on the actual values, starting from the Gaussian
  Lloyd-Max centroids; this adapts to Laplace/heavy-tailed, biased and
  sparse tensors instead of assuming a Gaussian);
* optional randomized Hadamard rotation of each group (seeded sign
  flips + Walsh-Hadamard transform, exactly invertible), which spreads
  outliers across the group instead of letting one huge weight wreck
  the group scale;
* optional exact storage of the largest-magnitude outliers
  (index + float16 value), with the rest quantized normally;
* optional per-group centering (stored mean) for biased tensors;
* entropy coding of the codes with rANS when that is smaller than
  packed codes + LZMA (both are tried; the smaller wins);
* log-quantized 8-bit group scales, so very large or very small
  weights cannot overflow/underflow a float16 scale.

Format v2 (this version) is a small JSON header plus binary sections;
no pickle anywhere.  Payloads written by 0.3.0 (format v1) still
decode.  Payloads from <=0.2.0 used a self-cancelling
``arcsin(x) + arccos(x)`` transform (identically pi/2) and pickle;
they are rejected with a clear error, as before.

Honest limits
-------------
2-bit quantization is lossy: relative RMSE around 0.33 on Gaussian
weights is what 2 bits buys, and no transform makes that disappear.
Rotation and outlier extraction help a great deal on heavy-tailed and
outlier-contaminated weights (the kind real LLM weights have), and
3/4-bit modes reconstruct far better at lower ratio, but this is a
weight-reconstruction compressor, not a GPTQ/AWQ/GGUF replacement: it
does no calibration, no Hessian-aware error compensation and no
fine-tuning, and no model-accuracy claim is made.  Whether a given
model tolerates the error must be measured on that model.
"""

from __future__ import annotations

import argparse
import io
import json
import lzma
import struct
import sys

import numpy as np

__all__ = [
    "CTTCompressor",
    "CTT2BitResonanceCompressor",
    "compression_stats",
    "compress_file",
    "decompress_file",
    "main",
]

__version__ = "0.4.0"

_MAGIC = b"CTT2"
_CONTAINER_MAGIC = b"CTTC"
_FORMAT_VERSION = 2
_V1_HEADER = struct.Struct("<4sBBHIQ")
_V1_CENTROIDS = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
_SEED = 1234
_SAMPLE_CAP = 262144

# Lloyd-Max centroids for a unit-variance Gaussian (starting point for
# the fitted codebook).
_GAUSSIAN_CENTROIDS = {
    2: [-1.5104, -0.4528, 0.4528, 1.5104],
    3: [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
    4: [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881,
        -0.1284, 0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690,
        2.7326,
    ],
}


# ----------------------------------------------------------------------
# input handling
# ----------------------------------------------------------------------
def _as_float32_array(data) -> np.ndarray:
    """Accept a numpy array, array-like, or a torch tensor (duck-typed,
    so torch is not a dependency).  Reject anything that would silently
    lose information."""
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
    arr = np.asarray(data)
    if arr.dtype.kind == "c":
        raise ValueError("complex input is not supported; compress real and "
                         "imaginary parts separately")
    if arr.dtype.kind in "OUS":
        raise ValueError(f"input dtype {arr.dtype} is not numeric")
    if arr.dtype.kind == "f" and arr.dtype.itemsize > 4:
        if arr.size and not np.all(np.isfinite(arr)):
            raise ValueError("input contains NaN or infinite values")
        if arr.size and np.max(np.abs(arr)) > np.finfo(np.float32).max:
            raise ValueError("input magnitude exceeds float32 range")
    out = (np.array(arr, dtype=np.float32) if arr.ndim == 0
           else np.ascontiguousarray(arr, dtype=np.float32))
    if out.size and not np.all(np.isfinite(out)):
        raise ValueError("input contains NaN or infinite values")
    return out


# ----------------------------------------------------------------------
# transforms and code packing
# ----------------------------------------------------------------------
def _fwht(blocks: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform along axis 1 (self-inverse)."""
    a = blocks.astype(np.float64).copy()
    h = 1
    width = a.shape[1]
    while h < width:
        a = a.reshape(a.shape[0], -1, h * 2)
        x = a[:, :, :h].copy()
        y = a[:, :, h:].copy()
        a[:, :, :h] = x + y
        a[:, :, h:] = x - y
        a = a.reshape(a.shape[0], -1)
        h *= 2
    return a / np.sqrt(width)


def _signs(group_size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=group_size)


def _pack_codes(codes: np.ndarray, bits: int) -> bytes:
    bit_rows = np.unpackbits(codes.astype(np.uint8)[:, None], axis=1)[:, 8 - bits:]
    return np.packbits(bit_rows.ravel()).tobytes()


def _unpack_codes(raw: bytes, count: int, bits: int) -> np.ndarray:
    bits_arr = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    need = count * bits
    if len(bits_arr) < need:
        raise ValueError("truncated code stream")
    rows = bits_arr[:need].reshape(count, bits)
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint8)
    return (rows * weights).sum(axis=1).astype(np.uint8)


# ----------------------------------------------------------------------
# rANS entropy coding (optional; only used when smaller)
# ----------------------------------------------------------------------
_RANS_BITS = 12
_RANS_L = 1 << 23


def _rans_freqs(codes: np.ndarray, levels: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=levels).astype(np.float64)
    total = 1 << _RANS_BITS
    freq = np.maximum(1, np.round(counts / max(1, counts.sum()) * total)).astype(int)
    while freq.sum() > total:
        freq[np.argmax(freq)] -= 1
    while freq.sum() < total:
        freq[np.argmin(freq)] += 1
    return freq


def _rans_encode(codes: np.ndarray, freq: np.ndarray) -> bytes:
    cum = np.concatenate([[0], np.cumsum(freq)])
    state = _RANS_L
    out = bytearray()
    for sym in codes[::-1]:
        f = int(freq[sym])
        x_max = ((_RANS_L >> _RANS_BITS) << 8) * f
        while state >= x_max:
            out.append(state & 0xFF)
            state >>= 8
        state = ((state // f) << _RANS_BITS) + (state % f) + int(cum[sym])
    return struct.pack("<I", state) + bytes(out[::-1])


def _rans_decode(raw: bytes, count: int, freq: np.ndarray) -> np.ndarray:
    if len(raw) < 4:
        raise ValueError("truncated rANS stream")
    (state,) = struct.unpack_from("<I", raw)
    data = raw[4:]
    cum = np.concatenate([[0], np.cumsum(freq)])
    # slot -> symbol table
    table = np.repeat(np.arange(len(freq)), freq)
    codes = np.empty(count, dtype=np.uint8)
    pos = 0
    mask = (1 << _RANS_BITS) - 1
    for i in range(count):
        slot = state & mask
        sym = int(table[slot])
        codes[i] = sym
        state = int(freq[sym]) * (state >> _RANS_BITS) + slot - int(cum[sym])
        while state < _RANS_L:
            if pos >= len(data):
                raise ValueError("truncated rANS stream")
            state = (state << 8) | data[pos]
            pos += 1
    return codes


# ----------------------------------------------------------------------
# core quantizer
# ----------------------------------------------------------------------
def _quantize(flat: np.ndarray, bits: int, group: int, center: bool,
              fit_codebook: bool = True):
    """Quantize a flat float64 array.

    Returns (codes, scales, means_or_None, codebook, reconstruction).
    """
    n = len(flat)
    n_groups = (n + group - 1) // group if n else 0
    cent = np.array(_GAUSSIAN_CENTROIDS[bits], dtype=np.float64)
    if n == 0:
        return (np.zeros(0, dtype=np.uint8), np.zeros(0), None, cent,
                np.zeros(0))
    padded = np.pad(flat, (0, n_groups * group - n)).reshape(n_groups, group)
    if center:
        means = padded.mean(axis=1)
        # The padded tail must not drag the last group's mean.
        tail = n_groups * group - n
        if tail:
            means[-1] = flat[(n_groups - 1) * group:].mean()
        work = padded - means[:, None]
    else:
        means = None
        work = padded
    scales = np.sqrt(np.mean(work ** 2, axis=1))
    scales = np.where(scales > 0, scales, 1.0)
    codes = np.zeros((n_groups, group), dtype=np.uint8)
    for _ in range(6):
        thr = (cent[:-1] + cent[1:]) / 2
        codes = np.digitize(work / scales[:, None], thr).astype(np.uint8)
        chosen = cent[codes]
        denom = np.sum(chosen * chosen, axis=1)
        numer = np.sum(work * chosen, axis=1)
        fitted = np.where(denom > 0, numer / np.maximum(denom, 1e-12), scales)
        scales = np.where(fitted > 0, fitted, scales)
        if fit_codebook:
            norm = (work / scales[:, None]).ravel()
            flat_codes = codes.ravel()
            sums = np.bincount(flat_codes, weights=norm, minlength=len(cent))
            counts = np.bincount(flat_codes, minlength=len(cent))
            new_cent = np.where(counts > 10, sums / np.maximum(counts, 1), cent)
            if np.all(np.diff(new_cent) > 1e-9):
                cent = new_cent
    thr = (cent[:-1] + cent[1:]) / 2
    codes = np.digitize(work / scales[:, None], thr).astype(np.uint8)
    zero_groups = np.all(work == 0, axis=1)
    scales = np.where(zero_groups, 0.0, scales)
    rec = cent[codes] * scales[:, None]
    if means is not None:
        rec = rec + means[:, None]
    return (codes.ravel()[:n], scales, means, cent, rec.ravel()[:n])


class CTTCompressor:
    """Low-bit weight compressor with measured auto-configuration.

    Parameters
    ----------
    bits: 2, 3 or 4 bits per weight (default 2).
    group_size: values sharing one scale (default 64).  Must be a power
        of two for Hadamard rotation to be available.
    rotation: ``"auto"`` (default), ``True`` or ``False``.
    center: ``"auto"`` (default), ``True`` or ``False`` — per-group mean.
    outlier_fraction: ``"auto"`` (default), 0, or a fraction such as
        0.001 stored exactly.
    entropy: ``"auto"`` (default; rANS if smaller), ``"rans"`` or
        ``"packed"``.
    seed: rotation sign seed (stored in the header).
    """

    def __init__(self, bits: int = 2, group_size: int = 64,
                 rotation="auto", center="auto", outlier_fraction="auto",
                 entropy: str = "auto", seed: int = _SEED):
        if bits not in (2, 3, 4):
            raise ValueError(f"bits must be 2, 3 or 4, got {bits!r}")
        if int(group_size) != group_size or group_size <= 0:
            raise ValueError(f"group_size must be a positive integer, "
                             f"got {group_size!r}")
        for name, val in (("rotation", rotation), ("center", center)):
            if val not in ("auto", True, False):
                raise ValueError(f"{name} must be 'auto', True or False")
        if outlier_fraction != "auto" and not (0 <= float(outlier_fraction) < 0.5):
            raise ValueError("outlier_fraction must be 'auto' or in [0, 0.5)")
        if entropy not in ("auto", "rans", "packed"):
            raise ValueError("entropy must be 'auto', 'rans' or 'packed'")
        if rotation is True and (group_size & (group_size - 1)):
            raise ValueError("rotation requires a power-of-two group_size")
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.rotation = rotation
        self.center = center
        self.outlier_fraction = outlier_fraction
        self.entropy = entropy
        self.seed = int(seed)

    # -- candidate evaluation -------------------------------------------
    def _candidates(self):
        rots = [False, True] if self.rotation == "auto" else [self.rotation]
        if self.group_size & (self.group_size - 1):
            rots = [False]
        centers = [False, True] if self.center == "auto" else [self.center]
        outs = ([0.0, 0.001] if self.outlier_fraction == "auto"
                else [float(self.outlier_fraction)])
        combos = []
        for r in rots:
            for c in centers:
                for o in outs:
                    if r and c:
                        continue  # measured: never wins, skip the work
                    combos.append((r, c, o))
        return combos

    def _encode_config(self, flat, rotate, center, outlier_fraction, fast=False):
        """Encode flat float64 with one configuration.

        Returns (blob, reconstruction_float64)."""
        n = len(flat)
        group = self.group_size
        rms = float(np.sqrt(np.mean(flat ** 2))) if n else 0.0
        work = flat.copy()
        out_idx = np.zeros(0, dtype=np.uint32)
        out_val = np.zeros(0, dtype=np.float64)
        if outlier_fraction > 0 and n >= 1024:
            k = max(1, int(n * outlier_fraction))
            threshold = np.partition(np.abs(work), n - k)[n - k]
            out_idx = np.where(np.abs(work) >= threshold)[0][:k].astype(np.uint32)
            out_val = work[out_idx].copy()
            work[out_idx] = 0.0
        if rotate:
            n_groups = (n + group - 1) // group
            padded = np.pad(work, (0, n_groups * group - n)).reshape(n_groups, group)
            signs = _signs(group, self.seed)
            work = _fwht(padded * signs).ravel()[:n]
        codes, scales, means, cent, rec = _quantize(
            work, self.bits, group, center)
        if rotate:
            n_groups = (n + group - 1) // group
            padded_rec = np.pad(rec, (0, n_groups * group - n)).reshape(n_groups, group)
            rec = (_fwht(padded_rec) * signs).ravel()[:n]
        if len(out_idx):
            rec = rec.copy()
            rec[out_idx] = out_val

        # --- serialize ---
        sections = {}
        # scales: 0 = zero group, 1..255 log-quantized
        nz = scales[scales > 0]
        if len(nz):
            lo, hi = float(np.log(nz.min())), float(np.log(nz.max()))
            if hi <= lo:
                hi = lo + 1e-6
            q = np.where(
                scales > 0,
                1 + np.round((np.log(np.maximum(scales, 1e-300)) - lo)
                             / (hi - lo) * 254),
                0).astype(np.uint8)
        else:
            lo, hi, q = 0.0, 1.0, np.zeros(len(scales), dtype=np.uint8)
        sections["scales"] = ("lzma", lzma.compress(q.tobytes(), preset=6))
        if means is not None:
            norm_means = (means / rms if rms > 0 else means).astype("<f2")
            sections["means"] = ("lzma", lzma.compress(norm_means.tobytes(), preset=6))
        if len(out_idx):
            payload = (out_idx.astype("<u4").tobytes()
                       + (out_val / rms if rms > 0 else out_val)
                       .astype("<f2").tobytes())
            sections["outliers"] = ("lzma", lzma.compress(payload, preset=6))
        packed = lzma.compress(_pack_codes(codes, self.bits), preset=6)
        if fast or self.entropy == "packed":
            sections["codes"] = ("packed-lzma", packed)
            freq = None
        else:
            freq = _rans_freqs(codes, 1 << self.bits)
            rans = _rans_encode(codes, freq)
            if self.entropy == "rans" or len(rans) < len(packed):
                sections["codes"] = ("rans", rans)
            else:
                sections["codes"] = ("packed-lzma", packed)
                freq = None
        header = {
            "bits": self.bits, "group": group, "n": n,
            "rotate": bool(rotate), "center": bool(center),
            "seed": self.seed, "rms": rms,
            "codebook": [float(c) for c in cent],
            "scale_log_range": [lo, hi],
            "outlier_count": int(len(out_idx)),
            "rans_freq": ([int(f) for f in freq] if freq is not None else None),
            "sections": {},
        }
        body = bytearray()
        for name, (codec, blob) in sections.items():
            header["sections"][name] = [codec, len(body), len(blob)]
            body += blob
        return header, bytes(body), rec

    def compress(self, data) -> bytes:
        """Compress a float tensor/array to bytes."""
        blob, _ = self.compress_with_stats(data)
        return blob

    def compress_with_stats(self, data):
        """Compress and return (blob, stats dict)."""
        arr = _as_float32_array(data)
        shape = list(arr.shape)
        flat = arr.ravel().astype(np.float64)
        n = len(flat)
        combos = self._candidates()
        if len(combos) == 1 or n == 0:
            chosen = combos[0] if combos else (False, False, 0.0)
            header, body, rec = self._encode_config(flat, *chosen)
        else:
            # Choose the configuration on a sample, encode once in full.
            if n > _SAMPLE_CAP:
                starts = np.linspace(0, n - _SAMPLE_CAP // 4, 4).astype(int)
                sample = np.concatenate(
                    [flat[s:s + _SAMPLE_CAP // 4] for s in starts])
            else:
                sample = flat
            var = float(np.mean(sample ** 2)) or 1.0
            best = None
            for combo in combos:
                h, b, r = self._encode_config(sample, *combo, fast=True)
                mse = float(np.mean((sample - r) ** 2))
                bpw = (len(b) + 256) * 8 / max(1, len(sample))
                score = mse / var + 0.02 * bpw
                if best is None or score < best[0]:
                    best = (score, combo)
            chosen = best[1]
            header, body, rec = self._encode_config(flat, *chosen)
        header["shape"] = shape
        header_json = json.dumps(header).encode()
        blob = (_MAGIC + bytes([_FORMAT_VERSION])
                + struct.pack("<I", len(header_json)) + header_json + body)
        stats = compression_stats(arr, blob, rec.reshape(arr.shape)
                                  if n else arr)
        stats.update({
            "bits": self.bits, "group_size": self.group_size,
            "rotation": bool(chosen[0]), "center": bool(chosen[1]),
            "outlier_fraction": float(chosen[2]),
            "entropy": header["sections"]["codes"][0],
        })
        return blob, stats

    # -- decoding ---------------------------------------------------------
    def decompress(self, compressed_data: bytes) -> np.ndarray:
        """Decompress bytes from :meth:`compress` (0.4.0 or 0.3.0 format)."""
        data = bytes(compressed_data)
        if len(data) < 5 or data[:4] != _MAGIC:
            raise ValueError(
                "not a CTT2 stream (payloads from <=0.2.0 used a broken "
                "transform and pickle, and are not readable)")
        version = data[4]
        if version == 1:
            return _decompress_v1(data)
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported CTT2 format version {version}")
        if len(data) < 9:
            raise ValueError("truncated CTT2 header")
        (hlen,) = struct.unpack_from("<I", data, 5)
        if len(data) < 9 + hlen:
            raise ValueError("truncated CTT2 header")
        try:
            header = json.loads(data[9:9 + hlen])
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"corrupt CTT2 header: {exc}") from exc
        body = data[9 + hlen:]
        return _decode_v2(header, body)


def _section(header, body, name):
    try:
        codec, offset, length = header["sections"][name]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing section {name!r}") from exc
    raw = body[offset:offset + length]
    if len(raw) != length:
        raise ValueError(f"truncated section {name!r}")
    return codec, raw


def _decode_v2(header, body) -> np.ndarray:
    try:
        bits = int(header["bits"]); group = int(header["group"])
        n = int(header["n"]); shape = [int(d) for d in header["shape"]]
        cent = np.array(header["codebook"], dtype=np.float64)
        lo, hi = (float(v) for v in header["scale_log_range"])
        rms = float(header["rms"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"corrupt CTT2 header: {exc}") from exc
    if bits not in (2, 3, 4) or group <= 0 or n < 0 or len(cent) != (1 << bits):
        raise ValueError("corrupt CTT2 header values")
    expected = 1
    for d in shape:
        expected *= d
    if expected != n and not (not shape and n == 1):
        raise ValueError("header shape does not match element count")
    if n == 0:
        return np.zeros(shape, dtype=np.float32)
    n_groups = (n + group - 1) // group

    codec, raw = _section(header, body, "scales")
    try:
        q = np.frombuffer(lzma.decompress(raw), dtype=np.uint8)
    except lzma.LZMAError as exc:
        raise ValueError(f"corrupt scales section: {exc}") from exc
    if len(q) != n_groups:
        raise ValueError("scales section size mismatch")
    scales = np.where(q > 0, np.exp(lo + (q.astype(np.float64) - 1) / 254
                                     * (hi - lo)), 0.0)

    codec, raw = _section(header, body, "codes")
    if codec == "rans":
        freq = np.array(header.get("rans_freq") or [], dtype=int)
        if len(freq) != (1 << bits) or freq.sum() != (1 << _RANS_BITS):
            raise ValueError("corrupt rANS frequency table")
        codes = _rans_decode(raw, n, freq)
    elif codec == "packed-lzma":
        try:
            codes = _unpack_codes(lzma.decompress(raw), n, bits)
        except lzma.LZMAError as exc:
            raise ValueError(f"corrupt codes section: {exc}") from exc
    else:
        raise ValueError(f"unknown codes codec {codec!r}")

    codes = np.pad(codes, (0, n_groups * group - n)).reshape(n_groups, group)
    rec = cent[codes] * scales[:, None]
    if header.get("center"):
        codec, raw = _section(header, body, "means")
        try:
            means = np.frombuffer(lzma.decompress(raw), dtype="<f2")
        except lzma.LZMAError as exc:
            raise ValueError(f"corrupt means section: {exc}") from exc
        if len(means) != n_groups:
            raise ValueError("means section size mismatch")
        rec = rec + (means.astype(np.float64) * rms)[:, None]
    rec = rec.ravel()[:n]
    if header.get("rotate"):
        padded = np.pad(rec, (0, n_groups * group - n)).reshape(n_groups, group)
        rec = (_fwht(padded) * _signs(group, int(header.get("seed", _SEED)))
               ).ravel()[:n]
    outlier_count = int(header.get("outlier_count", 0))
    if outlier_count:
        codec, raw = _section(header, body, "outliers")
        try:
            payload = lzma.decompress(raw)
        except lzma.LZMAError as exc:
            raise ValueError(f"corrupt outliers section: {exc}") from exc
        if len(payload) != outlier_count * 6:
            raise ValueError("outliers section size mismatch")
        idx = np.frombuffer(payload[:outlier_count * 4], dtype="<u4")
        vals = np.frombuffer(payload[outlier_count * 4:], dtype="<f2")
        if len(idx) and int(idx.max()) >= n:
            raise ValueError("outlier index out of range")
        rec = rec.copy()
        rec[idx] = vals.astype(np.float64) * rms
    return rec.reshape(tuple(shape)).astype(np.float32)


def _decompress_v1(data: bytes) -> np.ndarray:
    """Decode a 0.3.0 (format v1) payload."""
    if len(data) < _V1_HEADER.size:
        raise ValueError("payload too short to be a CTT2 stream")
    magic, version, ndim, _reserved, group, n = _V1_HEADER.unpack_from(data)
    if magic != _MAGIC or version != 1:
        raise ValueError("not a CTT2 v1 stream")
    if group <= 0:
        raise ValueError("corrupt CTT2 v1 header: group size 0")
    offset = _V1_HEADER.size
    if len(data) < offset + 8 * ndim:
        raise ValueError("truncated CTT2 v1 header")
    shape = []
    for _ in range(ndim):
        (dim,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        shape.append(dim)
    expected = 1
    for d in shape:
        expected *= d
    if expected != n and not (ndim == 0 and n == 1):
        raise ValueError("header shape does not match element count")
    try:
        payload = lzma.decompress(data[offset:])
    except lzma.LZMAError as exc:
        raise ValueError(f"corrupt CTT2 v1 payload: {exc}") from exc
    if n == 0:
        return np.zeros(shape, dtype=np.float32)
    n_groups = (n + group - 1) // group
    scale_bytes = n_groups * 2
    if len(payload) < scale_bytes:
        raise ValueError("truncated CTT2 v1 payload")
    scales = (np.frombuffer(payload[:scale_bytes], dtype="<f2")
              .astype(np.float32).reshape(n_groups, 1))
    codes = _unpack_codes(payload[scale_bytes:], n, 2)
    codes = np.pad(codes, (0, n_groups * group - n)).reshape(n_groups, group)
    rec = (_V1_CENTROIDS[codes] * scales).ravel()[:n]
    return rec.reshape(tuple(shape)).astype(np.float32)


class CTT2BitResonanceCompressor(CTTCompressor):
    """Backward-compatible name from 0.3.0.

    ``target_bits`` now accepts 2, 3 or 4 (0.3.0 accepted only 2).
    """

    def __init__(self, target_bits: int = 2, group_size: int = 64, **kwargs):
        super().__init__(bits=target_bits, group_size=group_size, **kwargs)
        self.target_bits = target_bits


def compression_stats(original, blob: bytes, reconstructed=None) -> dict:
    """Ratio / correlation / relative RMSE of a compressed tensor."""
    arr = _as_float32_array(original)
    if reconstructed is None:
        reconstructed = CTTCompressor().decompress(blob)
    rec = np.asarray(reconstructed, dtype=np.float64)
    orig = arr.astype(np.float64)
    denom = float(np.sqrt(np.mean(orig ** 2))) if orig.size else 0.0
    rel = (float(np.sqrt(np.mean((orig - rec) ** 2))) / denom
           if denom > 0 else 0.0)
    if orig.size > 1 and np.std(orig) > 0 and np.std(rec) > 0:
        corr = float(np.corrcoef(orig.ravel(), rec.ravel())[0, 1])
    else:
        corr = 1.0 if np.array_equal(orig, rec) else 0.0
    return {
        "elements": int(arr.size),
        "original_bytes": int(arr.nbytes),
        "compressed_bytes": int(len(blob)),
        "ratio": float(arr.nbytes / len(blob)) if blob else 0.0,
        "bits_per_weight": float(len(blob) * 8 / arr.size) if arr.size else 0.0,
        "correlation": corr,
        "relative_rmse": rel,
    }


# ----------------------------------------------------------------------
# file formats: .npy / .npz / .safetensors  <->  .ctt container
# ----------------------------------------------------------------------
_SAFETENSORS_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U64": np.uint64, "U32": np.uint32, "U16": np.uint16, "U8": np.uint8,
    "BOOL": np.bool_,
}


def _read_safetensors(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 8:
        raise ValueError("not a safetensors file")
    (hlen,) = struct.unpack_from("<Q", raw)
    header = json.loads(raw[8:8 + hlen])
    body = raw[8 + hlen:]
    tensors, metadata = {}, {}
    for name, info in header.items():
        if name == "__metadata__":
            metadata = info
            continue
        start, end = info["data_offsets"]
        chunk = body[start:end]
        if info["dtype"] == "BF16":
            vals = np.frombuffer(chunk, dtype="<u2").astype(np.uint32) << 16
            arr = vals.view(np.float32)
        elif info["dtype"] in _SAFETENSORS_DTYPES:
            arr = np.frombuffer(chunk, dtype=_SAFETENSORS_DTYPES[info["dtype"]])
        else:
            raise ValueError(f"unsupported safetensors dtype {info['dtype']}")
        tensors[name] = np.array(arr).reshape(info["shape"])
    return tensors, metadata


def _write_safetensors(path, tensors, metadata=None):
    header, body = {}, bytearray()
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header[name] = {
            "dtype": "F32", "shape": list(arr.shape),
            "data_offsets": [len(body), len(body) + arr.nbytes],
        }
        body += arr.tobytes()
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    header_json = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        fh.write(body)


def _read_tensors(path):
    lower = str(path).lower()
    if lower.endswith(".npy"):
        return {"tensor": np.load(path)}, {}
    if lower.endswith(".npz"):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}, {}
    if lower.endswith(".safetensors"):
        return _read_safetensors(path)
    raise ValueError(f"unsupported input format: {path} "
                     "(use .npy, .npz or .safetensors)")


def compress_file(in_path, out_path, bits: int = 2, group_size: int = 64,
                  **kwargs) -> list:
    """Compress every float tensor in a .npy/.npz/.safetensors file into
    a .ctt container.  Non-float arrays are stored raw.  Returns a list
    of per-tensor stats dicts."""
    tensors, metadata = _read_tensors(in_path)
    compressor = CTTCompressor(bits=bits, group_size=group_size, **kwargs)
    entries, blobs, report = [], [], []
    for name, arr in tensors.items():
        if arr.dtype.kind == "f" and arr.size:
            blob, stats = compressor.compress_with_stats(arr)
            entries.append({"name": name, "codec": "ctt",
                            "shape": list(arr.shape), "length": len(blob)})
            blobs.append(blob)
            report.append({"name": name, **stats})
        else:
            buf = io.BytesIO()
            np.save(buf, arr)
            raw = buf.getvalue()
            entries.append({"name": name, "codec": "raw-npy",
                            "shape": list(arr.shape), "length": len(raw)})
            blobs.append(raw)
            report.append({"name": name, "elements": int(arr.size),
                           "original_bytes": int(arr.nbytes),
                           "compressed_bytes": len(raw),
                           "ratio": arr.nbytes / max(1, len(raw)),
                           "correlation": 1.0, "relative_rmse": 0.0})
    manifest = {"format": "ctt-container", "version": 1,
                "metadata": metadata, "entries": entries}
    manifest_json = json.dumps(manifest).encode()
    with open(out_path, "wb") as fh:
        fh.write(_CONTAINER_MAGIC)
        fh.write(struct.pack("<I", len(manifest_json)))
        fh.write(manifest_json)
        for blob in blobs:
            fh.write(blob)
    return report


def decompress_file(in_path, out_path) -> list:
    """Decompress a .ctt container to .npy/.npz/.safetensors (by the
    output extension).  Tensors come back as float32."""
    with open(in_path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 8 or raw[:4] != _CONTAINER_MAGIC:
        raise ValueError("not a .ctt container")
    (mlen,) = struct.unpack_from("<I", raw, 4)
    manifest = json.loads(raw[8:8 + mlen])
    offset = 8 + mlen
    tensors, names = {}, []
    compressor = CTTCompressor()
    for entry in manifest["entries"]:
        blob = raw[offset:offset + entry["length"]]
        if len(blob) != entry["length"]:
            raise ValueError("truncated .ctt container")
        offset += entry["length"]
        if entry["codec"] == "ctt":
            tensors[entry["name"]] = compressor.decompress(blob)
        else:
            tensors[entry["name"]] = np.load(io.BytesIO(blob))
        names.append(entry["name"])
    lower = str(out_path).lower()
    if lower.endswith(".npy"):
        if len(tensors) != 1:
            raise ValueError("container holds multiple tensors; "
                             "decompress to .npz or .safetensors")
        np.save(out_path, next(iter(tensors.values())))
    elif lower.endswith(".npz"):
        np.savez(out_path, **tensors)
    elif lower.endswith(".safetensors"):
        _write_safetensors(out_path, tensors, manifest.get("metadata"))
    else:
        raise ValueError(f"unsupported output format: {out_path} "
                         "(use .npy, .npz or .safetensors)")
    return names


def _print_report(report):
    total_orig = total_comp = 0
    for row in report:
        total_orig += row["original_bytes"]
        total_comp += row["compressed_bytes"]
        print(f"{row['name']}: {row['elements']} elements, "
              f"{row['original_bytes']} -> {row['compressed_bytes']} bytes "
              f"({row['ratio']:.2f}x), corr {row['correlation']:.4f}, "
              f"relRMSE {row['relative_rmse']:.4f}")
    if total_comp:
        print(f"total: {total_orig} -> {total_comp} bytes "
              f"({total_orig / total_comp:.2f}x)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctt-compress",
        description="Compress/decompress neural-network weight files "
                    "(.npy/.npz/.safetensors <-> .ctt).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_comp = sub.add_parser("compress", help="compress a weight file")
    p_comp.add_argument("input")
    p_comp.add_argument("output")
    p_comp.add_argument("--bits", type=int, default=2, choices=(2, 3, 4))
    p_comp.add_argument("--group-size", type=int, default=64)
    p_comp.add_argument("--no-rotation", action="store_true")
    p_comp.add_argument("--no-outliers", action="store_true")
    p_decomp = sub.add_parser("decompress", help="decompress a .ctt file")
    p_decomp.add_argument("input")
    p_decomp.add_argument("output")
    args = parser.parse_args(argv)
    try:
        if args.command == "compress":
            kwargs = {}
            if args.no_rotation:
                kwargs["rotation"] = False
            if args.no_outliers:
                kwargs["outlier_fraction"] = 0.0
            report = compress_file(args.input, args.output, bits=args.bits,
                                   group_size=args.group_size, **kwargs)
            _print_report(report)
        else:
            names = decompress_file(args.input, args.output)
            print(f"wrote {len(names)} tensor(s) to {args.output}")
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
