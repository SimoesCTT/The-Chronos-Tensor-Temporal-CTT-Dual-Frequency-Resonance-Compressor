"""CTT weight compressor (see dual_frequency_lzma)."""

try:
    from .dual_frequency_lzma import CTT2BitResonanceCompressor, CTTCompressor
except ImportError:  # flat-module layout (pip install / repo root)
    from dual_frequency_lzma import CTT2BitResonanceCompressor, CTTCompressor

__all__ = ["CTTCompressor", "CTT2BitResonanceCompressor"]
