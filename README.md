# CTT Weight Compressor

A correct, honest low-bit quantizer for neural-network weight tensors,
in pure NumPy (no torch dependency), with a CLI for `.npy`, `.npz` and
`.safetensors` weight files. 2, 3 or 4 bits per weight.

Version 0.4.0 rebuilt the compressor around techniques that measurably
work on the weight distributions real models actually have —
heavy-tailed, outlier-contaminated, biased and sparse — instead of
assuming every tensor is a tidy Gaussian:

- **Per-group fitted scales + per-tensor fitted codebook.** Groups of
  64 values share a scale; the reconstruction levels start at the
  Gaussian Lloyd-Max centroids and are then fitted to the tensor's own
  values by Lloyd iterations, so Laplace/heavy-tailed, biased and
  sparse tensors get levels that match them.
- **Randomized Hadamard rotation** (seeded sign flips + Walsh-Hadamard
  transform per group, exactly invertible) spreads outliers across
  their group instead of letting one huge weight wreck the group scale.
- **Exact outlier storage**: the largest-magnitude 0.1% of values can
  be stored exactly (index + float16) while the rest quantizes.
- **Per-group centering** for biased tensors (biases, embeddings,
  norm weights).
- **Entropy coding**: codes are rANS-coded when that beats packed
  codes + LZMA; both are tried and the smaller wins.
- **Log-quantized 8-bit group scales**, so very large or very small
  weights cannot overflow or underflow a float16 scale (a real 0.3.0
  failure mode).

In the default `auto` mode the compressor tries the combinations on a
sample of the tensor and keeps the best rate/distortion trade-off for
that tensor. Every choice is recorded in the header; decoding needs
no configuration. Payloads written by 0.3.0 still decode.

## Install

```bash
pip install ctt-dual-frequency
```

```python
import numpy as np
from dual_frequency_lzma import CTTCompressor

weights = (np.random.default_rng(0).standard_normal((512, 512)) * 0.05).astype(np.float32)
compressor = CTTCompressor(bits=2)          # 2, 3 or 4
blob, stats = compressor.compress_with_stats(weights)
reconstructed = compressor.decompress(blob)
print(stats["ratio"], stats["correlation"], stats["relative_rmse"])
# 15.36 0.9445 0.3286
```

The 0.3.0 class name still works: `CTT2BitResonanceCompressor`
(now also accepting `target_bits=3` or `4`). Torch tensors are
accepted by duck-typing (`detach().cpu().numpy()`); torch itself is
not required.

## Command line

```bash
ctt-compress compress model.safetensors model.ctt --bits 4
ctt-compress decompress model.ctt model_out.safetensors
# or: python3 -m dual_frequency_lzma compress weights.npz weights.ctt
```

Compression prints a per-tensor report (ratio, correlation, relative
RMSE) so you can see exactly what each tensor lost before you ship it.
`.npy`, `.npz` and `.safetensors` (including BF16 input) are read
without extra dependencies; non-float arrays are stored raw;
decompressed tensors come back as float32.

## Measured performance

`python3 benchmarks/benchmark.py` (seed 7, float32 512×512 tensors,
ratio versus raw float32 bytes). Baselines: plain per-tensor 2-bit,
per-group affine (min/max) 2- and 4-bit, and the 0.3.0 algorithm.

| Dataset | Method | Ratio | Correlation | Relative RMSE |
|---|---|---:|---:|---:|
| Gaussian | plain per-tensor 2-bit | 24.48× | 0.8637 | 0.5943 |
| | per-group affine 2-bit | 15.92× | 0.9141 | 0.4491 |
| | 0.3.0 2-bit | 15.03× | 0.9427 | 0.3337 |
| | **0.4.0 2-bit auto** | **15.33×** | **0.9447** | **0.3278** |
| | 0.4.0 3-bit auto | 10.62× | 0.9853 | 0.1706 |
| | 0.4.0 4-bit auto | 8.19× | 0.9960 | 0.0893 |
| Laplace (heavy tail) | plain per-tensor 2-bit | 27.19× | 0.7766 | 0.9980 |
| | per-group affine 2-bit | 17.31× | 0.8756 | 0.5605 |
| | 0.3.0 2-bit | 15.92× | 0.9093 | 0.4161 |
| | **0.4.0 2-bit auto** | **15.33×** | **0.9457** | **0.3251** |
| | 0.4.0 4-bit auto | 8.18× | 0.9961 | 0.0886 |
| Gaussian + 0.1% outliers ×20 | plain per-tensor 2-bit | 25.45× | 0.7468 | 0.7170 |
| | per-group affine 2-bit | 16.00× | 0.8859 | 0.5276 |
| | 0.3.0 2-bit | 15.10× | 0.8410 | 0.5410 |
| | **0.4.0 2-bit auto** | **15.36×** | **0.9605** | **0.2782** |
| | 0.4.0 4-bit auto | 8.12× | 0.9972 | 0.0747 |
| Low-rank(16) + noise | 0.3.0 2-bit | 15.00× | 0.9428 | 0.3333 |
| | **0.4.0 2-bit auto** | **15.33×** | **0.9450** | **0.3271** |
| Biased (mean 0.03, sd 0.02) | 0.3.0 2-bit | 21.17× | 0.8690 | 0.2891 |
| | **0.4.0 2-bit auto** | **14.18×** | **0.9454** | **0.1808** |
| Sparse 90% zeros | 0.3.0 2-bit | 36.65× | 0.8169 | 0.7604 |
| | **0.4.0 2-bit auto** | **51.31×** | **0.9594** | **0.2819** |

The headline: on outlier-contaminated weights — the closest of these
to real LLM weights — 0.4.0 at 2 bits reconstructs with about half
the relative RMSE of 0.3.0 (0.278 vs 0.541) at a slightly better
ratio. On clean Gaussian weights it is a small win, because 0.3.0's
Gaussian Lloyd-Max design was already near-optimal there; no
transform beats the rate/distortion limit, and this README does not
claim otherwise. The biased case trades ratio for much lower error,
which is the trade the auto mode is tuned to make.

## What was wrong before

Versions up to 0.2.0 claimed 33.27× compression, 0.8408 correlation,
and "ResNet-18 → 1.34MB". Those claims were misleading and are
withdrawn. The old transform was built from `arcsin(x) + arccos(x)`,
which is identically π/2 for every `x`, so it reduced to a constant
plus a ~0.00025·x term; its inverse then reconstructed a
near-constant tensor (on Gaussian weights: correlation 0.8515 but
relative RMSE 3.43). Correlation alone hid the failure. The paper in
this repository describes the old method and is superseded by this
README.

0.3.0 was mathematically correct but limited: Gaussian-only levels,
no outlier handling, float16 scales that overflow on large weights,
only 2 bits, and no file/CLI tooling. 0.4.0 fixes those; 0.3.0
payloads still decode, ≤0.2.0 payloads are rejected (broken transform
plus pickle, which is unsafe to load from untrusted sources).

## Honest limits

- 2-bit quantization is lossy. Relative RMSE around 0.33 on Gaussian
  weights is what 2 bits buys. Whether a given model tolerates it
  must be measured on that model and task; expect to need
  fine-tuning, mixed precision, or both for real networks. No
  classification-accuracy claim is made here, and none was measured.
- This is a weight-reconstruction compressor, not a GPTQ/AWQ/GGUF
  replacement: no calibration data, no Hessian-aware error
  compensation, no activation awareness. On a real LLM those methods
  will beat it at the same bit width. What it offers is a small,
  dependency-light, honestly measured quantizer with file tooling.
- `auto` mode tries several configurations on a sample, so encoding
  is slower than a single fixed configuration (about 0.6 s for a
  512×512 tensor; decoding about 0.1 s, dominated by the Python rANS
  loop). Force `rotation=False, center=False, outlier_fraction=0,
  entropy="packed"` for the fast path.
- Group size is configurable (`group_size=64` default; rotation needs
  a power of two). Smaller groups reconstruct better and compress
  worse.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

16 tests, no torch required: all bit modes, outlier/Laplace/biased/
sparse quality bounds, shapes and dtypes (including non-contiguous,
integer, huge/tiny scales), forced modes, 0.3.0 payload decoding,
`.npz`/`.npy`/`.safetensors` file round-trips, CLI, and rejection of
bad input and corrupt payloads.

## Licence

MIT.
