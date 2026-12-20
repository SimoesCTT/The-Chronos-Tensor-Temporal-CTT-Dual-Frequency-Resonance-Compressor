"""CTT 2-bit weight compressor (see dual_frequency_lzma)."""

try:
    from .dual_frequency_lzma import CTT2BitResonanceCompressor
except ImportError:  # flat-module layout (pip install / repo root)
    from dual_frequency_lzma import CTT2BitResonanceCompressor

__all__ = ["CTT2BitResonanceCompressor"]
