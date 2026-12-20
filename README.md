# CTT 2-Bit Weight Compressor

A correct 2-bit quantizer for neural-network weight tensors, in pure
NumPy (no torch dependency). The flattened tensor is split into groups
of 64 values; each group gets four reconstruction levels — the
Lloyd-Max centroids for a Gaussian, `[-1.5104, -0.4528, 0.4528, 1.5104]`
— times a per-group scale fitted by alternating assignment and
least-squares updates. Codes are packed four per byte, scales stored as
float16, and the payload is LZMA-compressed behind a small binary
header. No pickle.

## Install

```bash
pip install ctt-dual-frequency
```

```python
import numpy as np
from dual_frequency_lzma import CTT2BitResonanceCompressor

weights = (np.random.default_rng(0).standard_normal((512, 512)) * 0.05).astype(np.float32)
compressor = CTT2BitResonanceCompressor()
blob = compressor.compress(weights)
reconstructed = compressor.decompress(blob)
```

Torch tensors are accepted by duck-typing (`detach().cpu().numpy()`);
torch itself is not required.

## Measured performance

`python3 benchmarks/benchmark.py` (seed 7, float32 inputs, ratio
versus the raw float32 bytes). The baseline is plain per-tensor 2-bit
quantization: one percentile scale, uniform levels, same packing and
LZMA.

| Dataset | Method | Ratio | Correlation | Relative RMSE |
|---|---|---:|---:|---:|
| Gaussian 512×512 (σ=0.05) | this compressor | 15.03× | 0.9427 | 0.3337 |
| | plain per-tensor 2-bit | 25.63× | 0.8511 | 0.6374 |
| Conv-like 64×3×7×7 (σ=0.1) | this compressor | 13.81× | 0.9414 | 0.3372 |
| | plain per-tensor 2-bit | 20.54× | 0.8509 | 0.6401 |
| Gaussian + 200 outliers ×20 | this compressor | 15.10× | 0.8690 | 0.4948 |
| | plain per-tensor 2-bit | 26.95× | 0.7646 | 0.7381 |
| Laplace 512×512 (b=0.035) | this compressor | 15.89× | 0.9087 | 0.4174 |
| | plain per-tensor 2-bit | 28.25× | 0.7553 | 1.1531 |

The baseline compresses further because its code distribution has
lower entropy; it reconstructs roughly twice as badly. That is the
honest trade-off of 2-bit quantization, and no transform makes it
disappear.

## What was wrong before 0.3.0

Versions up to 0.2.0 claimed 33.27× compression, 0.8408 correlation,
and "ResNet-18 → 1.34MB". Those claims were misleading and are
withdrawn. The old transform was built from `arcsin(x) + arccos(x)`,
which is identically π/2 for every `x`, so it reduced to a constant
plus a ~0.00025·x term; its inverse then reconstructed a
near-constant tensor (on Gaussian weights: correlation 0.8515 but
relative RMSE 3.43, reconstructed standard deviation ~1e-7 versus
0.05 original). Correlation alone hid the failure. The paper in this
repository describes the old method and is superseded by this README.

The compressed format changed in 0.3.0; payloads from ≤0.2.0 are not
readable by this version (they also used pickle, which is unsafe to
load from untrusted sources).

## Honest limits

- 2-bit quantization is lossy. Relative RMSE around 0.33 on Gaussian
  weights is what 2 bits buys; whether a given model tolerates it
  must be measured on that model and task. Expect to need
  fine-tuning, mixed precision, or both for real networks. No
  classification-accuracy claim is made here.
- Group size is configurable (`group_size=64` default). Smaller
  groups reconstruct better and compress worse (one float16 scale
  per group).
- Only `target_bits=2` is supported.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

12 tests, no torch required: round-trip quality bounds, odd shapes,
scalar/empty tensors, exact zeros, constant tensors, outliers, and
rejection of unsupported options and foreign payloads.

## Licence

MIT.
