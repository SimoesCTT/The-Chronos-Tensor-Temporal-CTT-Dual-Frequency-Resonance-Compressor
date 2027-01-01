#!/usr/bin/env python3
"""Backward-compatible entry points (kept working in 0.4.0).

Up to 0.2.0 this module applied the same self-cancelling
``arcsin(x) + arccos(x)`` transform as the main compressor; its
reconstruction collapsed the same way.  It now delegates to the
corrected compressor in :mod:`dual_frequency_lzma`, keeping the old
class name working.  The ResNet-18 demo imports torch lazily and
reports relative RMSE alongside correlation; it downloads pretrained
weights if they are not cached, so it only runs when invoked
explicitly.
"""

from __future__ import annotations

import time

import numpy as np

from dual_frequency_lzma import CTTCompressor


class CTTPercentileHybridCompressor(CTTCompressor):
    """Backward-compatible alias for the corrected compressor."""


def run_resnet_hybrid_pipeline(bits: int = 2):
    """Compress every ResNet-18 tensor and report honest metrics.

    Requires torch/torchvision (optional, not a package dependency).
    Note: this measures weight reconstruction only.  It does not
    measure classification accuracy; a model quantized to 2 bits
    everywhere will generally need fine-tuning or mixed precision to
    remain useful, and that must be evaluated on real data.
    """
    import torch  # noqa: F401  (presence check with a clear error)
    from torchvision import models

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    state = model.state_dict()
    compressor = CTTPercentileHybridCompressor(bits=bits)

    total_orig = total_comp = 0
    sq_err = 0.0
    sq_sig = 0.0
    t0 = time.time()
    for tensor in state.values():
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        if arr.size == 0:
            continue
        blob = compressor.compress(arr)
        rec = compressor.decompress(blob)
        total_orig += arr.nbytes
        total_comp += len(blob)
        sq_err += float(np.sum((arr.astype(np.float64) - rec) ** 2))
        sq_sig += float(np.sum(arr.astype(np.float64) ** 2))
    elapsed = time.time() - t0
    print(f"Original:   {total_orig / 1024 / 1024:.2f} MB (float32 state dict)")
    print(f"Compressed: {total_comp / 1024 / 1024:.2f} MB")
    print(f"Ratio:      {total_orig / max(1, total_comp):.2f}x")
    print(f"Relative RMSE (all tensors): {np.sqrt(sq_err / max(sq_sig, 1e-12)):.4f}")
    print(f"Time:       {elapsed:.2f}s")
    print("Accuracy impact not measured here; evaluate on real data.")


if __name__ == "__main__":
    run_resnet_hybrid_pipeline()
